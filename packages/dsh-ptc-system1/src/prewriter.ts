import type { Context } from '@deepseek-ai/cordis'
import type { StreamChunk } from '@deepseek-ai/dsh-llm'
import type { ObjectJsonSchema } from '@deepseek-ai/dsh-tools'
import { inferSystem1Json, inferSystem1PrewriteToolCall } from './inference.js'
import { mainIsomorphicPrewritePrefix, mainVisibleMessages } from './context.js'
import type { System1Candidate, System1Config, System1PrewriteInput, System1Prewriter } from './types.js'

export const DEFAULT_PREWRITE_TIMEOUT_MS = 45_000

interface SpeculativeEvolutionStreamHandle {
  push(chunk: StreamChunk): void
  complete(args: unknown): void
  abort(reason?: unknown): void
}

interface OptionalCodeEvolutionStreamService {
  beginSpeculativeStream?(agent: System1PrewriteInput['agent'], callId: string): SpeculativeEvolutionStreamHandle | undefined
}

const OPTIONAL_RUN_CODE_CONTROLS = ['timeoutMs', 'sandbox_permissions', 'justification'] as const

export const SYSTEM1_PREWRITE_SCHEMA: ObjectJsonSchema = {
  type: 'object',
  properties: {
    candidateCode: { type: 'string', description: 'Self-contained executable code that includes at least one concrete next physical action primitive (or invokes/declares/improves an action skill, never a read-only inspection-only or finish-only script), or an empty string if no safe physical continuation is justified.' },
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

function extractRootToolCandidate(argumentsJson: string, visibleText: string, maxChars: number): System1Candidate | undefined {
  let parsed: unknown
  try { parsed = JSON.parse(argumentsJson) } catch { throw new Error('Malformed speculative root tool call arguments') }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('Malformed speculative root tool call arguments')
  const raw = parsed as Record<string, unknown>
  if (typeof raw.code !== 'string') throw new Error('Speculative root tool call lacks string code')
  if (!raw.code.trim()) return undefined
  // Strip null optional control keys emitted by strict-schema models when normalizing description/code.
  for (const key of OPTIONAL_RUN_CODE_CONTROLS) {
    if (raw[key] === null) delete raw[key]
  }
  const description = typeof raw.description === 'string' && raw.description.trim()
    ? raw.description.trim().slice(0, 400)
    : 'Speculative physical continuation'
  const firstVisibleLine = visibleText.split(/\r?\n/).map(line => line.trim()).find(Boolean)
  const assumedContextSummary = firstVisibleLine
    ? firstVisibleLine.slice(0, 400)
    : 'Speculative main-agent continuation guarded by inline runtime checks and fresh admission verification.'
  return validateCandidate({ candidateCode: raw.code, assumedContextSummary, description }, maxChars)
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

/** Isomorphic read-only Main-Agent speculative prewriter: shares exact model/effort/system/tools without executing any tool. */
export class ReadOnlySystem1Prewriter implements System1Prewriter {
  constructor(private readonly ctx: Context, private readonly config: System1Config = {}) {}

  async prewrite(input: System1PrewriteInput): Promise<System1Candidate | undefined> {
    const config = this.config.admission ?? {}
    const maxContextChars = config.maxContextChars ?? 32_768
    if (input.currentCode.length > maxContextChars) return undefined
    const route = input.agent.model.current() ?? input.agent.options
    const sameMainRoute = Boolean(
      input.mainRequest
      && route.provider === input.mainRequest.provider
      && route.model === input.mainRequest.model,
    )
    // Capture before the first await so the authoring boundary stays fixed at submission.
    const prefix = sameMainRoute
      ? mainIsomorphicPrewritePrefix(input.agent)
      : mainVisibleMessages(input.agent)
    const hostContext = prefix.some(message => message.content.some(block => block.type === 'text' && block.text === input.context))
      ? '' : input.context
    // A host-only contract is mandatory evidence, not a head/tail summary.
    if (hostContext.length > maxContextChars) return undefined
    const maxChars = config.maxCandidateChars ?? 16_384
    const rootTool = this.config.rootToolName ?? 'run_code'
    const scope = deadlineScope(input.signal, config.prewriteTimeoutMs ?? DEFAULT_PREWRITE_TIMEOUT_MS)
    try {
      if (input.mainRequest) {
        const marker = 'CURRENT COMMITTED TOOL CALL (still executing; contextual evidence only, not a new call and not a result):\n'
        const hasCurrentCodeInPrefix = prefix.some(message =>
          message.content.some(block => {
            if (block.type !== 'text' || !block.text.startsWith(marker)) return false
            try {
              const call = JSON.parse(block.text.slice(marker.length)) as { arguments?: unknown }
              const args = typeof call.arguments === 'string' ? JSON.parse(call.arguments) as { code?: unknown } : undefined
              return args?.code === input.currentCode
            } catch {
              return false
            }
          }),
        )
        const isomorphicPrompt = [
          `Speculative next-turn preparation (read-only parallel prewrite): your current \`${rootTool}\` program is still executing. Act as the Main Agent: emit one brief visible line (<= 1 sentence) stating the concrete entry precondition of your candidate, alongside ONE compact, immediately executable \`${rootTool}\` tool call for a focused single-phase, cohesive, multi-step, guard-checked physical continuation once the current program finishes cleanly.`,
          'System 1 admission checks fresh post-action state and observations before executing this candidate and safely denies it if any precondition fails—so do NOT decline merely because the current program is still running or because it ends with routine phase-end camera/state logging. Whenever the current program is executing a multi-step approach, navigation, transit, or object transfer and the next physical phase and its localized coordinates/parameters are already known in prior visible context (such as descending/grasping or operating a localized fixture after an approach or navigation, transporting/placing after a grasp/lift, or starting the next localized subtask after a transfer/release/retreat), emit a compact, self-contained continuation (~10–25 lines) instead of declining. Favor direct primitives or calling already-cataloged skills so the candidate finishes quickly and runs immediately without waiting for compiler subagents—avoid introducing brand-new `@module` declarations or `@improve` refactors inside a speculative prewrite unless strictly required. Ensure starting preconditions honestly follow from what the currently executing program achieves, prefer clean verifiable runtime state preconditions over brittle or overly tight numeric thresholds (e.g., narrow actuator-opening bands or sub-centimeter tolerances) that contradict normal execution variance, read fresh state and observations at phase end, and never call `finish` or emit a read-only/inspection-only script.',
          'Only decline (brief text, NO tool call) when fresh post-action observations are strictly required to determine an unknown target, after pure exploratory perception with no known next step, or when the task should call `finish`. Do not repeat submitted actions, fabricate observations, mask errors, or add artificial waits.',
          ...(hostContext ? [`HOST CONTEXT AT SUBMISSION (quoted, not live observations):\n${hostContext}`] : []),
          ...(!hasCurrentCodeInPrefix ? [`CURRENT SUBMITTED PROGRAM (still executing):\n${input.currentCode}`] : []),
        ].join('\n\n')
        const codeEvolution = (this.ctx.get?.('codeEvolution' as never)
          ?? (input.agent as { ctx?: Context }).ctx?.get?.('codeEvolution' as never)) as OptionalCodeEvolutionStreamService | undefined
        const evoStream = codeEvolution?.beginSpeculativeStream?.(input.agent, input.runId)
        try {
          const result = await inferSystem1PrewriteToolCall(this.ctx, {
            agent: input.agent,
            runId: input.runId,
            rootToolName: rootTool,
            prompt: isomorphicPrompt,
            signal: scope.signal,
            template: input.mainRequest,
            prefix,
            config: this.config,
            pricing: config.pricing,
            maxOutputChars: maxChars * 4 + 20_000,
            maxTokens: config.maxTokens,
            onVisibleText: input.onVisibleText,
            onChunk: chunk => evoStream?.push(chunk),
          })
          if (!result.toolCall) {
            evoStream?.abort(new Error('Author declined to propose a next program'))
            return undefined
          }
          const candidate = extractRootToolCandidate(result.toolCall.arguments, result.visibleText, maxChars)
          if (!candidate) {
            evoStream?.abort(new Error('Author declined to propose a next program'))
            return undefined
          }
          evoStream?.complete({ code: candidate.candidateCode, description: candidate.description })
          return candidate
        } catch (error) {
          evoStream?.abort(error)
          throw error
        }
      }

      const prompt = [
        'Draft a self-contained next PTC program for the next safe physical continuation while the current program is still executing, using the visible main-session prefix captured at submission.',
        'The host ONLY executes speculative candidates that invoke at least one concrete physical action primitive (such as motion, grasping, manipulation, navigation, or invoking/declaring/improving an action skill) and do not call finish; read-only inspection-only scripts are unconditionally skipped by the host.',
        'IMPORTANT: Before your candidate ever executes, the System 1 admission judge will inspect the fresh post-action measured state and camera views after the current program finishes, and will safely deny the candidate if the visual or measured outcome does not match its starting preconditions. Every material precondition must be supported by fresh admission evidence or checked in code before the dependent action—do NOT decline merely because the current program has not finished yet or because visual verification happens at admission!',
        'Proactively draft a cohesive, multi-step, guard-checked physical continuation (or invoke/evolve a multi-stage skill) whenever the current program has a clear next phase whose targets or waypoints are already localized/known from the visible context—such as chaining open-gripper approach + grasp closure + low-speed verification lift (with inline proximity and non-empty finger-opening guards), raising to clearance + carrying to a localized placement waypoint + guarded release + vertical retreat, or invoking multi-stage evolved skills. Rely on realistic inline runtime guards (matching primitive tolerances, e.g. 0.02-0.03 m) and `system1-monitor` visual early-stop for mid-flight safety rather than limiting yourself to a single micro-primitive.',
        'If no safe, useful physical continuation can be specified—such as when the next target has not been localized yet, when the current program is pure exploratory perception/base repositioning without a known next waypoint, when the task should finish, or when an unresolved failure makes any next motion arbitrary—return all three fields as empty strings instead of an explanatory narrative.',
        'Do not execute code, use tools, modify files, invent observations or safety claims, predict results, or repeat already submitted actions. Use the same runtime, bindings, call conventions and return-value shapes as the main program; the candidate must be self-contained and must not rely on local variables or helpers from another program unless the runtime explicitly preserves them.',
        'When documented workspace or catalog evolved skill modules (such as `./skills/...` or listed repository functions) are available in the visible context, call them directly using their documented signature (or evolve/declare multi-stage skills via `@improve` / `@module` declarations when supported) instead of rewriting raw primitive sequences from scratch.',
        'For a documented iterative policy or skill macro, distinguish a further bounded invocation from replaying an already completed goal. If the visible contract and current program establish that the macro performs partial progress toward the same unfinished task, a candidate may request one further bounded invocation using the same documented task instruction, with live completion, terminal-state and failure guards supported by that API. Do not assume the predecessor succeeded, released an object or reached a waypoint; the independent admission judge must still verify fresh state and views. Prefer this contract-supported continuation over inventing low-level geometry from a predicted macro outcome. If safe resumption is not established by the visible contract and context, decline.',
        'Keep description to a brief action label. Write clean, idiomatic executable code with clean, verifiable runtime state preconditions (avoiding brittle hardcoded numerical geometry expressions), execute a cohesive multi-step physical continuation or multi-stage skill phase, then read fresh state and observations; avoid repeated context, unnecessary wrappers and verbose commentary. Do not mask errors, fabricate progress or add artificial waits to create overlap.',
        'In assumedContextSummary, write ONLY a minimal 1-line factual guard note (at most one short sentence) naming the concrete inline runtime checks or entry condition of candidateCode (e.g., reached waypoint proximity, expected gripper opening band, and active unfinished episode). Do NOT summarize prior context—the independent admission judge already receives the exact same committed main-session conversation context, completed predecessor run, fresh post-state, and live camera views—and do NOT demand unprovable negative visual guarantees from occluded views (such as clear space beneath a held object or zero tipping/interference). Missing information is unknown, not positive evidence of success or safety. Do not narrate predicted results or add alarming caveats about prior unrelated retries.',
        `Maximum candidate length: ${maxChars} characters. Maximum assumptions: 4000 characters. Maximum description: 400 characters.`,
        ...(hostContext ? [`HOST CONTEXT AT SUBMISSION (quoted, not live observations):\n${hostContext}`] : []),
        `CURRENT SUBMITTED PROGRAM (not yet completed):\n${input.currentCode}`,
      ].join('\n\n')
      const prewriteEffort = config.prewriteReasoningEffort ?? route.reasoningEffort
      const raw = await inferSystem1Json(this.ctx, {
        agent: input.agent,
        runId: input.runId,
        purpose: 'system1-prewrite',
        prompt,
        schema: SYSTEM1_PREWRITE_SCHEMA,
        signal: scope.signal,
        options: {
          maxTokens: config.maxTokens ?? 16_384,
          ...(prewriteEffort ? { reasoningEffort: prewriteEffort } : {}),
        },
        pricing: config.pricing,
        context: { config: this.config, history: [], prefix },
        maxOutputChars: maxChars * 4 + 20_000,
        onVisibleText: input.onVisibleText,
      })
      return validateCandidate(raw, maxChars)
    } finally { scope.dispose() }
  }
}
