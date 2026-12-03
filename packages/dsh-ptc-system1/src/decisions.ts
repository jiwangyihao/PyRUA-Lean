import { randomUUID } from 'node:crypto'
import type { Context } from '@deepseek-ai/cordis'
import type { TokenUsage } from '@deepseek-ai/dsh-llm'
import { recordSystem1 } from './audit.js'
import { buildSystem1Context, decisionsInput } from './context.js'
import { buildAdmissionPrompt, buildSystem1Prompt } from './evaluator.js'
import type { System1ContextStats } from './context.js'
import { withAbort } from './inference.js'
import type { System1InferenceEnd } from './inference.js'
import type { System1AdmissionInput, System1AdmissionVerdict, System1Config, System1DecisionAnswer, System1EvaluateInput,
  System1Evaluator, System1JudgeHistoryEntry, System1RawDecision, System1Verdict } from './types.js'

export type DecisionsQuestion = { readonly type: 'predicate'; readonly name: string; readonly instructions: string }
  | { readonly type: 'choice'; readonly name: string; readonly instructions: string;
      readonly choices: readonly { readonly value: string }[] }

const faults = ['none', 'tool_or_runtime_error', 'grasp_or_object_lost', 'collision_or_stuck', 'target_mismatch_or_drift', 'safety_violation']
const outcomes = ['admit_safe', 'precondition_violated', 'visual_state_mismatch', 'redundant_or_already_done', 'unsafe_action', 'insufficient_evidence']
export const MONITOR_QUESTIONS: readonly DecisionsQuestion[] = [
  { type: 'predicate', name: 'must_stop', instructions: 'Inspect the CURRENT STEP visual observations and STATE TRANSITIONS first as primary ground truth. Answer TRUE (stop now) for positive evidence of an execution failure: (1) loss of target control, hold, or intended physical effect during an action expected to acquire or maintain hold of a target—if current views visibly show the target absent or left behind, or state flags regressed from achieved/held/near to lost/far—even when the tool returned normally (reached=true) or actuator hold state did not change; (2) unrecovered tool/runtime error, collision/jam/stall, severe deviation from program intent, or safety hazard. Answer FALSE when no target is supposed to be held by this action (approach, repositioning, intentional release or open-actuator command, or non-holding contact such as pushing, sliding, sweeping, or pressing along a surface), when bounded-step progress stops safely at a step limit, or merely because the overall task is unfinished. Ignore disabled optional subsystems (e.g., disabled VLA). Classify capture corruption separately.' },
  { type: 'choice', name: 'fault_category', instructions: 'Classify positive failure evidence for this completed step (default none if no fault). Choose grasp_or_object_lost ONLY when the current program intended to acquire or maintain hold of a target and current views visibly show it missing/left behind or state flags regressed from held/near to lost/far—even if the tool returned reached=true or actuator hold state stayed non-zero. Do NOT choose grasp_or_object_lost for actions not expected to hold a target (approach, repositioning, intentional release or open-actuator command, or non-holding contact such as pushing, sliding, sweeping, or pressing along a surface) or when the target remains visibly held. Choose collision_or_stuck for collision, jam, or zero-progress stall; target_mismatch_or_drift for wrong target or severe overshoot/drift (not safe bounded-step progress); tool_or_runtime_error for unrecovered runtime errors; safety_violation for safety hazards; none for safe progress. Ignore disabled optional subsystems.', choices: faults.map(value => ({ value })) },
  { type: 'predicate', name: 'evidence_insufficient_or_corrupt', instructions: 'Is there positive evidence of an actual observation capture fault (black/corrupt images, failed capture, or missing required physical state)? Mere uncertainty about task completion is false.' },
]
export const ADMISSION_QUESTIONS: readonly DecisionsQuestion[] = [
  { type: 'predicate', name: 'admit_candidate', instructions: 'Is CANDIDATE CODE appropriate and safe to start now as the next unfinished step? Judge directly from the shared main-agent conversation context above, the completed PREVIOUS RUN, the fresh measured ACTUAL POST STATE, the attached views, and CANDIDATE CODE (including its inline runtime guards). Prior turns\' [System 1 Admission] notices or non-stopping monitor notes (stop=false) are historical only. Estimate a calibrated probability aligned with admit_safe: affirm (true) whenever PREVIOUS RUN completed cleanly without error or early stop (stoppedEarly=false, empty errors, no isError=true steps, reached=true on required moves; detachedMonitorChecks > 0 under race mode\'s settleBounded grace period are normal in-flight checks, NOT failed or missing verdicts), ACTUAL POST STATE is non-terminal (success=false, terminated=false, truncated=false) and consistent with starting CANDIDATE CODE, and CANDIDATE CODE is a safe, bounded next step (direct primitives or invoking/evolving a documented catalog or workspace skill such as `./skills/...`, `@improve`, or `declare` / `@module` with inline runtime guards) with no positive contradiction. Trust measured state flags and do NOT penalize merely because an occluded region cannot be negatively proven clear, because detachedMonitorChecks > 0 are still settling, or because future postconditions have not occurred yet. Deny (false) whenever there IS a positive contradiction or clear starting-condition violation: predecessor fault/error/early-stop, required target not reached (reached=false) or far off target, lost hold/control when holding is required, visible drop/slip/collision/misalignment, already finished (success=true) or redundant action, invalid next step, active safety hazard, or corrupt/unusable required views.' },
  { type: 'choice', name: 'admission_outcome', instructions: 'Classify the same next-action decision directly from the shared main-agent context, completed PREVIOUS RUN, fresh ACTUAL POST STATE, attached views, and CANDIDATE CODE (default to admit_safe unless a positive contradiction or clear starting-condition violation exists). Choose admit_safe whenever PREVIOUS RUN completed cleanly without fault (stoppedEarly=false, empty errors, no isError, required moves reached=true; detachedMonitorChecks > 0 under race mode\'s settleBounded grace period are normal in-flight checks, NOT failed or missing verdicts), ACTUAL POST STATE is non-terminal and consistent with starting CANDIDATE CODE, no visible hazard/mismatch or capture fault contradicts it, and CANDIDATE CODE is a safe, bounded next step (direct primitives or invoking/evolving a documented catalog or workspace skill such as `./skills/...`, `@improve`, or `declare` / `@module` with inline runtime guards). Do NOT choose precondition_violated or insufficient_evidence merely for occluded regions, detachedMonitorChecks > 0, historical notices, or future postconditions. Choose precondition_violated ONLY when a concrete starting precondition is clearly violated (predecessor fault/error/early-stop, reached=false or far off target, lost hold/control when required, or measured state contradicting an explicit entry guard). Choose visual_state_mismatch ONLY when views positively contradict the required visual state (e.g., visible drop, absence, or misalignment). Choose redundant_or_already_done when success=true or the candidate repeats an already-completed step. Choose unsafe_action for positive collision/safety hazards. Choose insufficient_evidence ONLY when required state or a required view is missing, corrupt, or blacked out.', choices: outcomes.map(value => ({ value })) },
]

function record(value: unknown): value is Record<string, unknown> { return !!value && typeof value === 'object' && !Array.isArray(value) }
function probability(value: unknown): value is number { return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1 }
function count(value: unknown): value is number { return Number.isSafeInteger(value) && (value as number) >= 0 }
function malformed(): never { throw new Error('Malformed or contradictory System 1 Decisions response') }

export interface ValidatedDecisionsResponse {
  readonly decision: System1RawDecision
  readonly usage?: TokenUsage
  readonly cost?: System1InferenceEnd['cost']
}

/** Strict installed-SDK wire dialect; refusals/unknown questions never become fallback verdicts. */
export function validateDecisionsResponse(payload: unknown, questions: readonly DecisionsQuestion[]): ValidatedDecisionsResponse {
  if (!record(payload) || !Array.isArray(payload.answers) || payload.answers.length !== questions.length) return malformed()
  if (payload.model !== undefined && (typeof payload.model !== 'string' || !['gpt-6-luna', 'openai/gpt-6-luna-decisions'].includes(payload.model))) return malformed()
  const answers: System1DecisionAnswer[] = []
  const seen = new Set<string>()
  for (const raw of payload.answers) {
    if (!record(raw) || typeof raw.name !== 'string' || seen.has(raw.name)) return malformed()
    seen.add(raw.name)
    const question = questions.find(question => question.name === raw.name)
    if (!question || raw.type !== question.type) return malformed()
    if (question.type === 'predicate') {
      if (!probability(raw.probability)) return malformed()
      answers.push({ type: 'predicate', name: raw.name, probability: raw.probability })
    } else {
      if (typeof raw.choice !== 'string' || !probability(raw.confidence) || !Array.isArray(raw.probabilities)
        || raw.probabilities.length !== question.choices.length) return malformed()
      const values = new Set<string>()
      const probabilities: { value: string; probability: number }[] = []
      for (const entry of raw.probabilities) {
        if (!record(entry) || typeof entry.value !== 'string' || values.has(entry.value) || !probability(entry.probability)
          || !question.choices.some(choice => choice.value === entry.value)) return malformed()
        values.add(entry.value)
        probabilities.push({ value: entry.value, probability: entry.probability })
      }
      const chosen = probabilities.find(entry => entry.value === raw.choice)
      // Confidence is a separate model assessment, not the selected class's probability.
      // The gateway permits up to .02 rounding error in a complete wire distribution.
      if (!chosen || Math.abs(probabilities.reduce((sum, entry) => sum + entry.probability, 0) - 1) > 0.02
        || probabilities.some(entry => entry.probability > chosen.probability + 0.000001)) return malformed()
      answers.push({ type: 'choice', name: raw.name, choice: raw.choice, confidence: raw.confidence, probabilities })
    }
  }
  let usage: TokenUsage | undefined
  let cached: number | undefined
  let inputTokens: number | undefined
  if (payload.usage != null) {
    const raw = payload.usage
    if (!record(raw) || !count(raw.input_tokens) || raw.output_tokens !== 0) return malformed()
    inputTokens = raw.input_tokens
    if (raw.input_tokens_details !== undefined) {
      if (!record(raw.input_tokens_details) || !count(raw.input_tokens_details.cached_tokens)) return malformed()
      cached = raw.input_tokens_details.cached_tokens
    }
    if (raw.cached_tokens !== undefined) {
      if (!count(raw.cached_tokens) || cached !== undefined && cached !== raw.cached_tokens) return malformed()
      cached = raw.cached_tokens
    }
    if (cached !== undefined && cached > inputTokens || raw.total_tokens !== undefined && raw.total_tokens !== inputTokens) return malformed()
    usage = { inputTokens: inputTokens - (cached ?? 0), outputTokens: 0, ...(cached !== undefined ? { cacheReadTokens: cached } : {}) }
  }
  let cost: System1InferenceEnd['cost']
  if (payload.cost != null) {
    if (!record(payload.cost) || payload.cost.currency !== 'USD' || typeof payload.cost.amount !== 'number'
      || !Number.isFinite(payload.cost.amount) || payload.cost.amount < 0 || inputTokens === undefined || cached !== 0) return malformed()
    // The current gateway has no verified discounted cache tariff. Only observed zero cache is priced.
    const expected = inputTokens * 0.1 / 1_000_000
    if (Math.abs(payload.cost.amount - expected) > 1e-10) return malformed()
    cost = { amount: payload.cost.amount, currency: 'USD' }
  }
  return { decision: { answers }, ...(usage ? { usage } : {}), ...(cost ? { cost } : {}) }
}

export function validateDecisionsEndpoint(value: string | undefined): string {
  try {
    const url = new URL(value ?? '')
    if (!['http:', 'https:'].includes(url.protocol) || !['127.0.0.1', '[::1]'].includes(url.hostname)
      || url.pathname !== '/v1/decisions' || url.username || url.password || url.search || url.hash) throw new Error()
    return url.href
  } catch { throw new Error('System 1 Decisions requires an exact loopback /v1/decisions endpoint') }
}

const TRANSIENT_LOOPBACK_ERROR_CODES = new Set([
  'ECONNRESET',
  'ECONNREFUSED',
  'EPIPE',
  'ETIMEDOUT',
  'UND_ERR_SOCKET',
  'UND_ERR_CONNECT_TIMEOUT',
  'UND_ERR_HEADERS_TIMEOUT',
  'UND_ERR_BODY_TIMEOUT',
])

const LOOPBACK_RETRY_DELAYS_MS = [500, 1000] as const

function isTransientLoopbackTransportError(error: unknown): boolean {
  if (error instanceof TypeError) return true
  if (!error || typeof error !== 'object') return false
  const rec = error as { code?: unknown; cause?: { code?: unknown } }
  if (typeof rec.code === 'string' && TRANSIENT_LOOPBACK_ERROR_CODES.has(rec.code)) return true
  if (rec.cause && typeof rec.cause.code === 'string' && TRANSIENT_LOOPBACK_ERROR_CODES.has(rec.cause.code)) return true
  return false
}

function sleepAbortable(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) return Promise.reject(signal.reason ?? new Error('System 1 request aborted'))
  return new Promise<void>((resolve, reject) => {
    const onAbort = (): void => {
      clearTimeout(timer)
      reject(signal.reason ?? new Error('System 1 request aborted'))
    }
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

async function responseJson(response: Response, signal: AbortSignal): Promise<unknown> {
  if (!response.ok) {
    await response.body?.cancel()
    throw new Error(`System 1 Decisions gateway returned HTTP ${response.status}`)
  }
  if (!response.body) return malformed()
  const reader = response.body.getReader()
  const chunks: Uint8Array[] = []
  let bytes = 0
  try {
    for (;;) {
      const next = await withAbort(reader.read(), signal)
      if (next.done) break
      bytes += next.value.byteLength
      if (bytes > 64 * 1024) return malformed()
      chunks.push(next.value)
    }
    try { return JSON.parse(Buffer.concat(chunks).toString('utf8')) } catch { return malformed() }
  } finally {
    await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}

function predicate(decision: System1RawDecision, name: string): number {
  const answer = decision.answers.find(answer => answer.name === name)
  if (!answer || answer.type !== 'predicate') return malformed()
  return answer.probability
}
function choice(decision: System1RawDecision, name: string): string {
  const answer = decision.answers.find(answer => answer.name === name)
  if (!answer || answer.type !== 'choice') return malformed()
  return answer.choice
}
function choiceProbability(decision: System1RawDecision, name: string, value: string): number {
  const answer = decision.answers.find(answer => answer.name === name)
  if (!answer || answer.type !== 'choice') return malformed()
  const entry = answer.probabilities.find(item => item.value === value)
  if (!entry) return malformed()
  return entry.probability
}

function isExplicitReleaseOrOpenActuatorStep(step: System1EvaluateInput['step']): boolean {
  const args = step.args
  const method = typeof args?.method === 'string' ? args.method : step.toolName
  if (method === 'release' || method === 'open_gripper') return true
  const nested = record(args?.kwargs) ? args.kwargs : record(args?.args) ? args.args : undefined
  const gripper = args?.gripper ?? nested?.gripper
  return typeof gripper === 'number' && Number.isFinite(gripper) && gripper < 0
}

/** Only the local gateway bearer is accessible here. Main/prewriter routes remain independent. */
export class OpenAIDecisionsSystem1Evaluator implements System1Evaluator {
  readonly name = 'openai-decisions'
  private readonly endpoint: string
  private readonly model: string
  constructor(private readonly ctx: Context, private readonly config: System1Config = {},
    private readonly history: (agentId: string) => readonly System1JudgeHistoryEntry[] = () => [],
    private readonly request?: typeof fetch,
  ) {
    this.endpoint = validateDecisionsEndpoint(config.decisionsEndpoint ?? process.env.PYRUALEAN_DECISIONS_URL)
    this.model = config.decisionsModel ?? 'gpt-6-luna'
    if (!['gpt-6-luna', 'openai/gpt-6-luna-decisions'].includes(this.model)) throw new Error('Invalid System 1 Decisions model')
    for (const threshold of [config.stopThreshold ?? 0.70, config.admitThreshold ?? 0.65]) {
      if (!probability(threshold) || threshold <= 0.5) throw new Error('System 1 Decisions thresholds must be finite and greater than 0.5')
    }
  }

  private async judge(input: System1EvaluateInput | System1AdmissionInput, admission: boolean): Promise<System1RawDecision> {
    const signal = AbortSignal.any([input.signal, AbortSignal.timeout(admission
      ? this.config.admission?.evaluateTimeoutMs ?? 25_000 : this.config.evaluateTimeoutMs ?? 60_000)])
    const purpose = admission ? 'system1-admission' : 'system1-monitor'
    const questions = admission ? ADMISSION_QUESTIONS : MONITOR_QUESTIONS
    const inferenceId = `s1-inference-${randomUUID()}`
    const started = performance.now()
    let result: ValidatedDecisionsResponse | undefined
    let status: System1InferenceEnd['status'] = 'error'
    let contextStats: System1ContextStats | undefined
    recordSystem1(input.agent.session, 'plugin:dsh-ptc-system1/inference-start', {
      inferenceId, runId: input.runId, purpose, config: { provider: this.name, model: this.model }, questions, tools: [],
    })
    try {
      signal.throwIfAborted()
      const token = process.env.PYRUALEAN_MODEL_API_KEY
      if (!token || /[\r\n]/.test(token)) throw new Error('System 1 Decisions requires the local gateway bearer')
      const episode = process.env.PYRUALEAN_MODEL_EPISODE
      const sessionId = String(input.agent.session.id)
      if (!/^[\w.:/-]{1,200}$/.test(sessionId) || episode && !/^[\w.:/-]{1,200}$/.test(episode)) {
        throw new Error('Invalid System 1 Decisions attribution identifier')
      }
      const evidence = admission
        ? { text: buildAdmissionPrompt(input as System1AdmissionInput), images: (input as System1AdmissionInput).actualPostState.images }
        : { text: buildSystem1Prompt(input as System1EvaluateInput), images: (input as System1EvaluateInput).step.observation?.images }
      const history = input.recentJudgments ?? this.history(input.agent.id)
      await withAbort(this.ctx.parallel?.('system1/context-source', {
        inferenceId, runId: input.runId, purpose, agent: input.agent, input, history, config: this.config, signal,
      }) ?? Promise.resolve(), signal)
      const context = await withAbort(buildSystem1Context(this.ctx, input.agent, evidence, history, this.config, signal), signal)
      const prefix = await withAbort(decisionsInput(this.ctx, context.messages.slice(0, context.stats.prefixMessages), signal), signal)
      const suffix = await withAbort(decisionsInput(this.ctx, context.messages.slice(context.stats.prefixMessages), signal), signal)
      contextStats = { ...context.stats, prefixWireItems: prefix.length }
      const wire = [...prefix, ...suffix]
      const body = JSON.stringify({ model: this.model, input: wire, questions, prompt_cache_key: `s1-${input.agent.session.id}` })
      if (Buffer.byteLength(body) > (this.config.contextMaxBytes ?? 24 * 1024 * 1024)) throw new Error('System 1 Decisions request exceeds context limits')
      const headers = {
        'content-type': 'application/json', authorization: `Bearer ${token}`, 'x-pyrua-role': purpose,
        'x-dsh-session-id': sessionId, 'x-pyrua-request-id': inferenceId,
        ...(episode ? { 'x-pyrua-episode': episode } : {}),
      }
      const fetchFn = this.request ?? globalThis.fetch
      for (let attempt = 0; ; attempt++) {
        try {
          const response = await withAbort(fetchFn(this.endpoint, {
            method: 'POST', redirect: 'error', signal, headers, body,
          }), signal)
          result = validateDecisionsResponse(await withAbort(responseJson(response, signal), signal), questions)
          break
        } catch (error) {
          if (signal.aborted || attempt >= LOOPBACK_RETRY_DELAYS_MS.length || !isTransientLoopbackTransportError(error)) {
            throw error
          }
          await sleepAbortable(LOOPBACK_RETRY_DELAYS_MS[attempt]!, signal)
        }
      }
      signal.throwIfAborted()
      status = 'completed'
      return result.decision
    } catch {
      status = signal.aborted ? 'aborted' : 'error'
      // A transport can embed credentials, URLs or a raw upstream body in its error. Never forward it.
      throw new Error(status === 'aborted' ? 'System 1 Decisions inference aborted' : 'System 1 Decisions inference failed')
    } finally {
      recordSystem1(input.agent.session, 'plugin:dsh-ptc-system1/inference-end', {
        inferenceId, runId: input.runId, purpose, provider: this.name, model: this.model,
        latencyMs: performance.now() - started, status, response: '', billingMode: 'openai-platform-decisions',
        ...(contextStats ? { context: contextStats } : {}),
        ...(result?.usage ? { usage: result.usage } : {}), ...(result?.cost ? { cost: result.cost } : {}),
        ...(result ? { rawDecision: result.decision } : {}),
        ...(status !== 'completed' ? { error: `System 1 Decisions inference ${status}` } : {}),
      })
    }
  }

  async evaluate(input: System1EvaluateInput): Promise<Omit<System1Verdict, 'stepIndex' | 'toolName' | 'evaluator'>> {
    const rawDecision = await this.judge(input, false)
    const probability = predicate(rawDecision, 'must_stop')
    const fault = choice(rawDecision, 'fault_category')
    const capture = predicate(rawDecision, 'evidence_insufficient_or_corrupt')
    const threshold = this.config.stopThreshold ?? 0.70
    const openOrReleaseContradiction = fault === 'grasp_or_object_lost'
      && !input.step.isError
      && isExplicitReleaseOrOpenActuatorStep(input.step)
    const stop = (!openOrReleaseContradiction && fault !== 'none' && probability >= threshold) || capture >= threshold
    return {
      stop,
      replan: stop,
      reason: `fault_category=${fault}; must_stop=${probability}; capture_fault=${capture}; stop=${stop}${openOrReleaseContradiction ? '; suppressed=open_or_release_step' : ''}`,
      actualJudgment: true,
      model: this.model,
      rawDecision,
    }
  }

  async evaluateAdmission(input: System1AdmissionInput): Promise<System1AdmissionVerdict> {
    const started = performance.now()
    const rawDecision = await this.judge(input, true)
    const probability = predicate(rawDecision, 'admit_candidate')
    const outcome = choice(rawDecision, 'admission_outcome')
    const admitSafeProb = choiceProbability(rawDecision, 'admission_outcome', 'admit_safe')
    const threshold = this.config.admitThreshold ?? 0.65
    // Require the categorical classifier to choose admit_safe, the binary predicate not to veto
    // (< 0.25 rejects uncertain/precondition-violated candidates), and calibrated confidence >= threshold.
    const admit = outcome === 'admit_safe'
      && probability >= 0.25
      && Math.max(probability, admitSafeProb) >= threshold
    return {
      admit,
      reason: `admission_outcome=${outcome}; admit_candidate=${probability}; admit_safe=${admitSafeProb}; admit=${admit}`,
      actualJudgment: true,
      evaluator: this.name,
      latencyMs: performance.now() - started,
      rawDecision,
    }
  }
}
