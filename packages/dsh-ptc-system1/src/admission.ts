import { randomUUID } from 'node:crypto'
import type { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import { createUserMessage, isAgentLoopRequest, markAgentLoopRequest, ToolCallId } from '@deepseek-ai/dsh-llm'
import type { ContentBlock, GenerateOptions, StreamChunk, ToolCallBlock, UserMessage } from '@deepseek-ai/dsh-llm'
import type { ToolBatchInput, ToolBatchResult, ToolExecutor } from '@deepseek-ai/dsh-tools'
import { ToolBatchExecutionError } from '@deepseek-ai/dsh-tools'
import { recordSystem1 } from './audit.js'
import { admittedExecutorPrograms, executionOwner } from './executor-program.js'
import type { AdmittedExecutorDispatch } from './executor-program.js'
import { withAbort } from './inference.js'
import { deadlineScope, DEFAULT_PREWRITE_TIMEOUT_MS, ReadOnlySystem1Prewriter, validateCandidate } from './prewriter.js'
import { MAX_REASON_CHARS } from './types.js'
import type { MainRequestTemplate, PtcSystem1Service, System1AdmissionHost, System1AdmissionVerdict, System1Candidate, System1MaterializedSkillContext, System1Observation, System1Prewriter, System1RunSummary } from './types.js'

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    'system1-admission': { kind: 'system1-admission'; runId: string; form: 'notice'; summary: string }
  }
}

declare module '@deepseek-ai/dsh-session' {
  interface PluginRecordMap {
    'plugin:dsh-ptc-system1/prewrite-start': { runId: string; precedingCallId: string; currentCode: string }
    'plugin:dsh-ptc-system1/prewrite-end': { runId: string; candidate?: System1Candidate; reason?: string; latencyMs: number }
    'plugin:dsh-ptc-system1/candidate-wait': { runId: string; maximumMs: number; initialMs: number; waitedMs: number; visibleChars: number; extended: boolean; outcome: CandidateWaitOutcome }
    'plugin:dsh-ptc-system1/admission': { runId: string; verdict: System1AdmissionVerdict; observation?: Omit<System1Observation, 'images'> }
    'plugin:dsh-ptc-system1/execution-start': { runId: string; precedingCallId: string; callId: string; name: string; arguments: string }
    'plugin:dsh-ptc-system1/execution-end': { runId: string; callId: string; concluded: boolean; results: readonly { callId: string; content: readonly ContentBlock[]; isError: boolean }[]; error?: string }
  }
}

type CandidateWaitOutcome = 'candidate' | 'no-candidate' | 'timeout' | 'aborted' | 'error'

export const SYSTEM1_EXECUTION_SECTION = {
  name: 'ptc-system1:execution',
  order: 5050,
  interpolate: false,
  text: [
    'System 1 online execution & monitoring:',
    '- Real-time visual and state monitoring runs concurrently after every physical action inside `run_code` and aborts remaining actions automatically if an object slips, a grasp is lost, a collision/jam occurs, or severe drift is detected.',
    '- Avoid `< 3s` micro-actions, fragmented 1-step probes, or redundant micro-adjustments: once target and destination coordinates are localized from your views, compose the cohesive multi-step physical phase in one `run_code` program (`approach -> grasp -> lift -> carry -> descend/place/operate`) instead of issuing isolated tiny probes or ending right after `lift` just to inspect a photo. If a slip or fault happens during lift or transit, System 1 visual monitoring stops the remaining blind motions immediately.',
    '- Execute direct full-segment motion primitives in free space rather than artificially slicing one smooth motion into multi-iteration micro-segment `move_to` loops with ultra-tight tolerances (e.g., `0.002 m`), and use practical contact tolerances (`>= 0.01–0.02 m` or bounded single continuous sweep passes) during intentional surface or fixture contact so normal contact progress does not repeatedly trigger `reached=false` stalls.',
    '- When System 1 stops a program early due to grasp/object loss or drift, immediately re-localize the target from fresh camera views and re-grasp rather than repeating stale coordinates.',
  ].join('\n'),
} as const

interface PendingAdmission {
  readonly runId: string
  readonly precedingCallId: string
  readonly agent: Agent
  readonly host: System1AdmissionHost
  readonly predecessorStarted: number
  readonly controller: AbortController
  readonly signal: AbortSignal
  readonly candidate: Promise<System1Candidate | undefined>
  readonly authorSignal: AbortSignal
  readonly authorDeadlineAt: number
  visibleChars: number
  initialCutoffAt?: number
  lastEligibleProgressAt?: number
  outcome?: CandidateWaitOutcome
  reason?: string
  externalCancelReason?: string
  earlyRunId?: string
  earlyDecision?: Promise<AdmissionDecision>
  consumed?: boolean
}

interface RacingSpeculation {
  readonly pending: PendingAdmission
  readonly host: System1AdmissionHost
  readonly summary: System1RunSummary
  readonly precedingCallId: string
  readonly completedAt: number
  readonly observationPromise: Promise<System1Observation | undefined>
  admissionRecorded: boolean
}

interface RaceDispatchedProgram {
  readonly runId: string
  readonly callId: string
  readonly arguments: string
  readonly agent: Agent
}

type RaceCandidateOutcome =
  | { readonly admitted: false }
  | {
      readonly admitted: true
      readonly candidate: System1Candidate
      readonly observation: System1Observation
      readonly verdict: System1AdmissionVerdict
      readonly callId: ReturnType<typeof ToolCallId>
      readonly argumentsJson: string
    }

export interface ProgramBodyCompletedNotice {
  readonly agent: Agent
  readonly callId: string
  readonly summary: System1RunSummary
  readonly completedAt: number
}

const coordinators = new WeakMap<PtcSystem1Service, System1AdmissionCoordinator>()

export function notifyProgramBodyCompleted(service: PtcSystem1Service, notice: ProgramBodyCompletedNotice): void {
  coordinators.get(service)?.onProgramBodyCompleted(notice)
}

export function isRaceModeActive(service: PtcSystem1Service, sessionId: string): boolean {
  return coordinators.get(service)?.isRaceActive(sessionId) ?? false
}

interface AdmissionDecision {
  readonly candidate?: System1Candidate
  readonly observation?: System1Observation
  readonly verdict: System1AdmissionVerdict
}

function reasonText(error: unknown): string {
  // Transport failures may contain raw API bodies or credentials; keep only their class.
  return error instanceof Error && /^[A-Za-z][A-Za-z0-9]*$/.test(error.name) ? error.name : 'AuxiliaryError'
}

function codeOf(input: ToolBatchInput, root: string): string | undefined {
  if (input.calls.length !== 1 || input.calls[0]?.name !== root) return undefined
  try {
    const args: unknown = JSON.parse(input.calls[0].arguments)
    if (args && typeof args === 'object' && !Array.isArray(args) && 'code' in args && typeof args.code === 'string') return args.code
  } catch { /* The canonical executor owns invalid argument feedback. */ }
  return undefined
}

function hasEvolutionCompilationDirectives(code: string): boolean {
  return /^\s*(?:\/\/|#)\s*@(?:module|improve)\b/m.test(code)
}

function verdictValid(verdict: System1AdmissionVerdict): boolean {
  return typeof verdict.admit === 'boolean' && typeof verdict.actualJudgment === 'boolean'
    && typeof verdict.reason === 'string' && !!verdict.reason.trim() && verdict.reason.length <= MAX_REASON_CHARS
    && typeof verdict.evaluator === 'string' && !!verdict.evaluator
    && Number.isFinite(verdict.latencyMs) && verdict.latencyMs >= 0
    && (!verdict.admit || verdict.actualJudgment)
}

function shouldNotifyDenial(verdict: System1AdmissionVerdict): boolean {
  // A below-threshold predicate denies dispatch. An admit_safe category identifies no anomaly to replan around.
  if (!verdict.actualJudgment || verdict.admit) return false
  if (!verdict.rawDecision) return true // Free-text evaluators supply the reason directly.
  const outcome = verdict.rawDecision.answers.find(answer => answer.name === 'admission_outcome')
  return outcome?.type === 'choice' && outcome.choice !== 'admit_safe'
}

function remainingTimeout(host: System1AdmissionHost, configured: number): number {
  const remaining = host.remainingTimeMs?.() ?? configured
  return Number.isFinite(remaining) ? Math.max(0, Math.min(configured, remaining)) : 0
}

/** Owns at most one speculation per Agent; never races cancellation against physical execution. */
export class System1AdmissionCoordinator {
  private readonly pending = new Map<string, PendingAdmission>()
  private readonly mainTemplates = new Map<string, MainRequestTemplate>()
  private readonly agentSessions = new Map<string, string>()
  private readonly racing = new Map<string, RacingSpeculation>()
  private readonly raceDispatched = new Map<string, RaceDispatchedProgram>()
  private readonly raceChainCounts = new Map<string, number>()
  private readonly internalRaceRequests = new WeakSet<object>()
  private readonly offLlmStream?: () => void
  private prewriter: System1Prewriter
  private disposed = false

  constructor(private readonly ctx: Context, private readonly service: PtcSystem1Service) {
    this.prewriter = new ReadOnlySystem1Prewriter(ctx, service.config)
    coordinators.set(service, this)
    if (typeof ctx.on === 'function') {
      try {
        this.offLlmStream = ctx.on('llm/stream', (request, next) => this.onLlmStream(request, next))
      } catch {
        /* Lightweight test scopes that only mock tools/* hooks omit llm/stream. */
      }
    }
  }

  setPrewriter(prewriter: System1Prewriter): void { this.prewriter = prewriter }

  clearAgent(agentId: string): void {
    this.raceChainCounts.delete(agentId)
    const sessionId = this.agentSessions.get(agentId)
    if (sessionId !== undefined) {
      this.agentSessions.delete(agentId)
      this.mainTemplates.delete(sessionId)
      const racing = this.racing.get(sessionId)
      if (racing && racing.pending.agent.id === agentId) {
        this.racing.delete(sessionId)
        this.cleanupRacing(racing, 'Agent cleared')
      }
    }
  }

  private abortSpeculativeEvolution(agent: Agent, runId: string, reason: unknown): void {
    const codeEvolution = (this.ctx.get?.('codeEvolution' as never)
      ?? (agent as { ctx?: Context }).ctx?.get?.('codeEvolution' as never)) as
      { abortSpeculativeStream?: (callId: string, reason?: unknown) => void } | undefined
    codeEvolution?.abortSpeculativeStream?.(runId, reason)
  }

  private shouldRaceWithMainAgent(sessionId: string): boolean {
    const configured = this.service.config.admission?.raceWithMainAgent
    if (configured !== undefined) return configured
    return this.mainTemplates.has(sessionId)
  }

  isRaceActive(sessionId: string): boolean {
    return !this.disposed && this.shouldRaceWithMainAgent(sessionId)
  }

  cancel(agentId: string, reason: string): void {
    admittedExecutorPrograms(this.service).cancel(agentId)
    const dispatched = this.raceDispatched.get(agentId)
    if (dispatched) {
      this.raceDispatched.delete(agentId)
      this.abortSpeculativeEvolution(dispatched.agent, dispatched.runId, new Error(reason))
    }
    for (const [sessionId, entry] of [...this.racing.entries()]) {
      if (entry.pending.agent.id === agentId) {
        this.racing.delete(sessionId)
        this.cleanupRacing(entry, reason)
      }
    }
    this.cancelPending(agentId, reason)
  }

  private cancelPending(agentId: string, reason: string): void {
    const pending = this.pending.get(agentId)
    if (!pending) return
    pending.externalCancelReason ??= reason
    pending.reason ??= reason
    pending.controller.abort(new Error(reason))
    if (!pending.consumed) this.abortSpeculativeEvolution(pending.agent, pending.runId, new Error(reason))
  }

  onProgramBodyCompleted(notice: ProgramBodyCompletedNotice): void {
    if (this.disposed) return
    const pending = this.pending.get(notice.agent.id)
    if (!pending || pending.earlyDecision) return
    if (pending.precedingCallId !== notice.callId) return
    if (executionOwner(pending.agent) !== executionOwner(notice.agent)
      || executionOwner(pending.agent.session) !== executionOwner(notice.agent.session)) return
    if (!this.active(pending, pending.host)) return
    // In live race mode, do not stall or abort an in-flight prewriter at body completion;
    // only overlap admission evaluation with monitor settlement when the prewriter is already done.
    if (this.shouldRaceWithMainAgent(pending.agent.session.id) && pending.outcome === undefined) return
    pending.earlyRunId = notice.summary.runId
    const decision = this.decide(
      pending,
      pending.host,
      notice.summary,
      notice.completedAt,
      Math.max(0, notice.completedAt - pending.predecessorStarted),
    )
    // Prevent unhandled rejections if execution fails before joining earlyDecision.
    void decision.catch(() => {})
    pending.earlyDecision = decision
  }

  dispose(): void {
    this.disposed = true
    this.offLlmStream?.()
    admittedExecutorPrograms(this.service).dispose()
    for (const id of [...this.pending.keys()]) this.cancel(id, 'System 1 admission disposed')
    for (const entry of [...this.racing.values()]) this.cleanupRacing(entry, 'System 1 admission disposed')
    for (const dispatched of [...this.raceDispatched.values()]) {
      this.abortSpeculativeEvolution(dispatched.agent, dispatched.runId, new Error('System 1 admission disposed'))
    }
    this.pending.clear()
    this.racing.clear()
    this.raceDispatched.clear()
    this.raceChainCounts.clear()
    this.mainTemplates.clear()
    this.agentSessions.clear()
  }

  wrapExecutor(executor: ToolExecutor, host: System1AdmissionHost): ToolExecutor {
    const existing = executor.sections ?? []
    const sections = existing.some(section => section.name === SYSTEM1_EXECUTION_SECTION.name)
      ? existing
      : [...existing, SYSTEM1_EXECUTION_SECTION]
    return {
      sections,
      describe: tools => executor.describe(tools),
      execute: input => this.execute(executor, host, input),
    }
  }

  private start(
    input: ToolBatchInput,
    code: string,
    host: System1AdmissionHost,
    predecessorStarted: number,
    materializedSkills?: System1MaterializedSkillContext,
  ): PendingAdmission {
    const agent = input.agent!
    this.agentSessions.set(agent.id, agent.session.id)
    this.cancelPending(agent.id, 'Superseded by a newer root execution')
    const controller = new AbortController()
    const signal = AbortSignal.any([input.signal, controller.signal])
    const runId = `s1-prefetch-${randomUUID()}`
    const precedingCallId = input.calls[0]!.id
    const started = performance.now()
    recordSystem1(agent.session, 'plugin:dsh-ptc-system1/prewrite-start', { runId, precedingCallId, currentCode: code })
    const authorDeadlineAt = performance.now() + remainingTimeout(host, this.service.config.admission?.prewriteTimeoutMs ?? DEFAULT_PREWRITE_TIMEOUT_MS)
    const author = deadlineScope(signal, Math.max(0, authorDeadlineAt - performance.now()))
    const authorSignal = author.signal
    // Store before invoking the author; cancellation hooks can fire synchronously during inference preparation.
    const deferred = Promise.withResolvers<System1Candidate | undefined>()
    const pending: PendingAdmission = { runId, precedingCallId, agent, host, predecessorStarted, controller, signal, candidate: deferred.promise,
      authorSignal, authorDeadlineAt, visibleChars: 0 }
    this.pending.set(agent.id, pending)
    const mainRequest = this.mainTemplates.get(agent.session.id)
    const work = (async () => {
      try {
        authorSignal.throwIfAborted()
        const raw = await withAbort(this.prewriter.prewrite({ runId, currentCode: code,
          context: host.prewriteContext ?? '', agent, signal: authorSignal,
          ...(mainRequest ? { mainRequest } : {}),
          ...(materializedSkills ? { materializedSkills } : {}),
          onVisibleText: characters => {
            const at = performance.now()
            if (authorSignal.aborted || pending.outcome || this.pending.get(agent.id) !== pending
              || at >= authorDeadlineAt || !Number.isSafeInteger(characters) || characters <= 0) return
            pending.visibleChars = Math.min(Number.MAX_SAFE_INTEGER, pending.visibleChars + characters)
            if (pending.visibleChars >= 64 && (pending.initialCutoffAt === undefined || at < pending.initialCutoffAt)) {
              pending.lastEligibleProgressAt = at
            }
          },
        }), authorSignal)
        authorSignal.throwIfAborted()
        if (performance.now() >= authorDeadlineAt) throw new DOMException('Author deadline expired', 'TimeoutError')
        if (this.pending.get(agent.id) !== pending) throw new Error('Stale speculative result')
        const candidate = raw === undefined ? undefined : validateCandidate(raw, this.service.config.admission?.maxCandidateChars ?? 16_384)
        pending.outcome = candidate ? 'candidate' : 'no-candidate'
        recordSystem1(agent.session, 'plugin:dsh-ptc-system1/prewrite-end', { runId, ...(candidate ? { candidate } : { reason: 'Author declined to propose a next program' }), latencyMs: performance.now() - started })
        deferred.resolve(candidate)
      } catch (error) {
        pending.reason ??= reasonText(error)
        pending.outcome = authorSignal.aborted ? (authorSignal.reason?.name === 'TimeoutError' ? 'timeout' : 'aborted')
          : error instanceof Error && error.name === 'TimeoutError' ? 'timeout' : 'error'
        this.abortSpeculativeEvolution(agent, runId, error)
        recordSystem1(agent.session, 'plugin:dsh-ptc-system1/prewrite-end', { runId, reason: pending.reason, latencyMs: performance.now() - started })
        deferred.resolve(undefined)
      } finally {
        author.dispose()
      }
    })()
    // A session append failure is not an inference failure and must reach the owning batch.
    void work.catch(deferred.reject)
    void pending.candidate.catch(() => {})
    return pending
  }

  private active(pending: PendingAdmission, host: System1AdmissionHost): boolean {
    return !this.disposed && !pending.signal.aborted && this.pending.get(pending.agent.id) === pending && host.canExecute()
  }

  private async notice(pending: PendingAdmission, reason: string, observation?: System1Observation): Promise<UserMessage> {
    let parts: ContentBlock[] = []
    if (observation?.images?.length) {
      const scope = deadlineScope(pending.signal, this.service.config.observation?.captureTimeoutMs ?? 2000)
      try {
        parts = await withAbort(this.ctx.attachments.admitPromptContent(observation.images.map(image => ({
          type: 'image' as const, data: image.data, mediaType: image.mimeType, ...(image.name ? { name: image.name } : {}),
        }))), scope.signal)
      } catch { /* Preserve the useful judgment without adding host delivery noise. */ }
      finally { scope.dispose() }
    }
    return createUserMessage({
      source: { kind: 'system1-admission', runId: pending.runId, form: 'notice', summary: reason.slice(0, 120) },
      content: [{ type: 'text', text: `[System 1 Admission]\nSpeculative prewritten continuation declined (the previous run completed normally; proceed directly with your next action from the fresh state/views).\n${reason}${observation ? `\nActual post-state: ${JSON.stringify({ ...observation, images: undefined })}` : ''}` }, ...parts],
    })
  }

  private async waitForCandidate(pending: PendingAdmission, host: System1AdmissionHost, completedAt: number, overlapMs: number): Promise<System1Candidate | undefined> {
    const configured = this.service.config.admission?.candidateWaitMs ?? 2000
    const maximumMs = remainingTimeout(host, Math.max(0, Math.min(configured,
      pending.outcome === 'candidate' || pending.outcome === 'no-candidate' ? configured : pending.authorDeadlineAt - completedAt)))
    const deadline = completedAt + maximumMs
    const initialMs = Math.min(maximumMs, configured <= 2000 ? configured : Math.max(2000, overlapMs))
    const initialDeadline = completedAt + initialMs
    // Timers may run late. Only a prefix already visible before this monotonic
    // cutoff can earn the extension; continue counting later text for audit only.
    pending.initialCutoffAt = initialDeadline
    let extended = false
    let outcome: CandidateWaitOutcome = 'error'
    const waitUntil = async (until: number): Promise<System1Candidate | undefined> => {
      const scope = deadlineScope(pending.signal, remainingTimeout(host, Math.max(0, until - performance.now())))
      try {
        const candidate = await withAbort(pending.candidate, scope.signal)
        scope.signal.throwIfAborted()
        if (performance.now() >= until || remainingTimeout(host, until - performance.now()) <= 0) {
          throw new DOMException('Candidate wait deadline expired', 'TimeoutError')
        }
        return candidate
      } finally { scope.dispose() }
    }
    try {
      let candidate: System1Candidate | undefined
      try { candidate = await waitUntil(initialDeadline) }
      catch (error) {
        const checkedAt = performance.now()
        // A substantial public prefix and a delta within the last two seconds are
        // evidence of productive authoring, not evidence that a candidate is safe.
        if (!(error instanceof Error && error.name === 'TimeoutError') || configured <= 2000
          || initialDeadline >= deadline || checkedAt >= deadline || !this.active(pending, host)
          || pending.authorSignal.aborted || remainingTimeout(host, deadline - checkedAt) <= 0
          || pending.lastEligibleProgressAt === undefined || pending.lastEligibleProgressAt >= initialDeadline
          || checkedAt - pending.lastEligibleProgressAt > 2000) throw error
        extended = true
        candidate = await waitUntil(deadline)
      }
      outcome = pending.outcome ?? (candidate ? 'candidate' : 'no-candidate')
      return candidate
    } catch (error) {
      outcome = pending.signal.aborted ? 'aborted' : error instanceof Error && error.name === 'TimeoutError' ? 'timeout' : 'error'
      pending.reason ??= outcome === 'timeout' ? 'Candidate wait deadline expired' : reasonText(error)
      pending.controller.abort(error)
      throw error
    } finally {
      recordSystem1(pending.agent.session, 'plugin:dsh-ptc-system1/candidate-wait', {
        runId: pending.runId, maximumMs, initialMs, waitedMs: Math.max(0, performance.now() - completedAt),
        visibleChars: pending.visibleChars, extended, outcome,
      })
    }
  }

  private async decide(pending: PendingAdmission, host: System1AdmissionHost, summary: System1RunSummary, completedAt: number, overlapMs: number): Promise<AdmissionDecision> {
    const started = performance.now()
    let observation: System1Observation | undefined
    const reject = (reason: string): AdmissionDecision => ({
      ...(observation ? { observation } : {}),
      verdict: { admit: false, reason: reason.slice(0, MAX_REASON_CHARS), actualJudgment: false, evaluator: 'host-admission', latencyMs: performance.now() - started },
    })
    try {
      if (!this.active(pending, host)) return reject(pending.reason ?? 'Host execution is no longer active')
      if (pending.outcome === 'no-candidate') {
        // Preserve the wait audit, but there is no program to judge against a fresh observation.
        await this.waitForCandidate(pending, host, completedAt, overlapMs)
        return reject(pending.reason ?? 'No speculative candidate is available')
      }
      let candidate: System1Candidate | undefined
      if (pending.outcome === 'candidate') {
        // Candidate already settled before program end: skip observation capture and
        // Decisions admission immediately if the host marks it as non-action (e.g. read-only state/show).
        candidate = await this.waitForCandidate(pending, host, completedAt, overlapMs)
        if (!this.active(pending, host)) return reject(pending.reason ?? 'Stale or canceled admission')
        if (!candidate) return reject(pending.reason ?? 'No speculative candidate is available')
        if (host.isActionProgram?.(candidate.candidateCode) === false) {
          return reject('Host skipped a non-action candidate')
        }
        const capture = deadlineScope(pending.signal, remainingTimeout(host, this.service.config.observation?.captureTimeoutMs ?? 2000))
        try {
          observation = await withAbort(Promise.resolve().then(() => this.service.capturePostObservation(capture.signal)), capture.signal)
        } finally { capture.dispose() }
      } else {
        const capture = deadlineScope(pending.signal, remainingTimeout(host, this.service.config.observation?.captureTimeoutMs ?? 2000))
        const [candidateResult, observationResult] = await Promise.allSettled([
          this.waitForCandidate(pending, host, completedAt, overlapMs),
          withAbort(Promise.resolve().then(() => this.service.capturePostObservation(capture.signal)), capture.signal),
        ]).finally(() => { capture.dispose() })
        if (observationResult.status === 'fulfilled') observation = observationResult.value
        else throw observationResult.reason
        if (candidateResult.status === 'rejected') throw candidateResult.reason
        candidate = candidateResult.value
      }
      if (!this.active(pending, host)) return reject(pending.reason ?? 'Stale or canceled admission')
      if (!candidate) return reject(pending.reason ?? 'No speculative candidate is available')
      if (host.isActionProgram?.(candidate.candidateCode) === false) {
        return reject('Host skipped a non-action candidate')
      }
      if (!observation || observation.captureError || observation.terminal) return reject(observation?.captureError ?? (observation?.terminal ? 'Backend is terminal' : 'No final observation is available'))
      if (observation.state === undefined || observation.state === null) return reject('No final state is available; admission requires fresh evidence')
      const last = summary.steps.at(-1)?.observation
      if (last?.program !== undefined && observation.program !== last.program
        || last?.sequence !== undefined && (observation.sequence === undefined || observation.sequence < last.sequence)) {
        return reject('Final observation has a stale program or sequence identity')
      }
      const evaluator = this.service.getEvaluator()
      if (!evaluator.evaluateAdmission) return reject('Configured System 1 evaluator does not implement admission')
      const scope = deadlineScope(pending.signal, remainingTimeout(host, this.service.config.admission?.evaluateTimeoutMs ?? 25_000))
      let verdict: System1AdmissionVerdict
      try {
        verdict = await withAbort(evaluator.evaluateAdmission({ candidateCode: candidate.candidateCode,
          assumedContextSummary: candidate.assumedContextSummary, actualPostState: observation, previousRunSummary: summary,
          policy: this.service.config.policy, signal: scope.signal, agent: pending.agent, runId: pending.runId,
          recentJudgments: this.service.recentJudgments(pending.agent.id),
        }), scope.signal)
      } finally { scope.dispose() }
      if (!verdictValid(verdict)) throw new Error('Invalid or non-model admission verdict')
      return { candidate, observation, verdict }
    } catch (error) {
      if (pending.externalCancelReason) return reject(pending.externalCancelReason)
      return reject(`Admission fallback: ${reasonText(error)}`)
    }
  }

  private cleanupRacing(racing: RacingSpeculation, reason: string, recordAudit = false): void {
    const { pending } = racing
    const effectiveReason = pending.externalCancelReason ?? pending.reason ?? reason
    if (recordAudit && !racing.admissionRecorded) {
      racing.admissionRecorded = true
      recordSystem1(pending.agent.session, 'plugin:dsh-ptc-system1/admission', {
        runId: pending.runId,
        verdict: { admit: false, reason: effectiveReason.slice(0, MAX_REASON_CHARS), actualJudgment: false, evaluator: 'host-admission', latencyMs: 0 },
      })
    }
    pending.reason ??= effectiveReason
    pending.controller.abort(new Error(effectiveReason))
    if (!pending.consumed) this.abortSpeculativeEvolution(pending.agent, pending.runId, new Error(effectiveReason))
    if (this.pending.get(pending.agent.id) === pending) this.pending.delete(pending.agent.id)
  }

  private onLlmStream(request: GenerateOptions, next: () => AsyncIterable<StreamChunk>): AsyncIterable<StreamChunk> {
    if (this.disposed || this.internalRaceRequests.has(request)) return next()
    if (request.purpose !== undefined || !request.sessionId) return next()
    const sessionId = String(request.sessionId)
    const rootTool = this.service.config.rootToolName
    if (Array.isArray(request.tools) && request.tools.some(tool => tool.name === rootTool)) {
      this.mainTemplates.set(sessionId, {
        sessionId,
        provider: request.provider,
        model: request.model,
        ...(request.reasoningEffort !== undefined ? { reasoningEffort: request.reasoningEffort } : {}),
        ...(request.system !== undefined ? { system: request.system } : {}),
        tools: [...request.tools],
        ...(request.toolHistory !== undefined ? { toolHistory: request.toolHistory } : {}),
        ...(request.maxTokens !== undefined ? { maxTokens: request.maxTokens } : {}),
      })
    }
    const racing = this.racing.get(sessionId)
    if (!racing) return next()
    this.racing.delete(sessionId)
    if (request.signal?.aborted || !this.active(racing.pending, racing.host)) {
      this.cleanupRacing(racing, 'Stale or canceled speculation before race', true)
      return next()
    }
    return this.raceMainAndSpeculative(request, next, racing)
  }

  private async evaluateRacingCandidate(
    racing: RacingSpeculation,
    signal: AbortSignal,
    isDecided: () => boolean,
  ): Promise<RaceCandidateOutcome> {
    const { pending, host, summary } = racing
    const started = performance.now()
    let observation: System1Observation | undefined
    const auditReject = (reason: string, verdict?: System1AdmissionVerdict): RaceCandidateOutcome => {
      if (!isDecided() && !signal.aborted && !racing.admissionRecorded) {
        racing.admissionRecorded = true
        const { images: _images, ...state } = observation ?? {}
        recordSystem1(pending.agent.session, 'plugin:dsh-ptc-system1/admission', {
          runId: pending.runId,
          verdict: verdict ?? {
            admit: false,
            reason: reason.slice(0, MAX_REASON_CHARS),
            actualJudgment: false,
            evaluator: 'host-admission',
            latencyMs: performance.now() - started,
          },
          ...(observation ? { observation: state } : {}),
        })
      }
      if (!pending.consumed) this.abortSpeculativeEvolution(pending.agent, pending.runId, new Error(reason))
      return { admitted: false }
    }
    try {
      let candidate: System1Candidate | undefined
      try {
        candidate = await withAbort(pending.candidate, signal)
      } catch (error) {
        if (isDecided() || signal.aborted || !this.active(pending, host)) return { admitted: false }
        return auditReject(`Admission fallback: ${reasonText(error)}`)
      }
      if (isDecided() || signal.aborted || !this.active(pending, host)) return { admitted: false }
      if (!candidate) return auditReject(pending.reason ?? 'No speculative candidate is available')
      if (host.isActionProgram?.(candidate.candidateCode) === false) {
        return auditReject('Host skipped a non-action candidate')
      }
      try {
        observation = await withAbort(racing.observationPromise, signal)
      } catch (error) {
        if (isDecided() || signal.aborted || !this.active(pending, host)) return { admitted: false }
        return auditReject(`Admission fallback: ${reasonText(error)}`)
      }
      if (isDecided() || signal.aborted || !this.active(pending, host)) return { admitted: false }
      if (!observation || observation.captureError || observation.terminal) {
        return auditReject(observation?.captureError ?? (observation?.terminal ? 'Backend is terminal' : 'No final observation is available'))
      }
      if (observation.state === undefined || observation.state === null) {
        return auditReject('No final state is available; admission requires fresh evidence')
      }
      const last = summary.steps.at(-1)?.observation
      if (last?.program !== undefined && observation.program !== last.program
        || last?.sequence !== undefined && (observation.sequence === undefined || observation.sequence < last.sequence)) {
        return auditReject('Final observation has a stale program or sequence identity')
      }
      const evaluator = this.service.getEvaluator()
      if (!evaluator.evaluateAdmission) return auditReject('Configured System 1 evaluator does not implement admission')
      const evalScope = deadlineScope(signal, remainingTimeout(host, this.service.config.admission?.evaluateTimeoutMs ?? 25_000))
      let verdict: System1AdmissionVerdict
      try {
        verdict = await withAbort(evaluator.evaluateAdmission({
          candidateCode: candidate.candidateCode,
          assumedContextSummary: candidate.assumedContextSummary,
          actualPostState: observation,
          previousRunSummary: summary,
          policy: this.service.config.policy,
          signal: evalScope.signal,
          agent: pending.agent,
          runId: pending.runId,
          recentJudgments: this.service.recentJudgments(pending.agent.id),
        }), evalScope.signal)
      } finally { evalScope.dispose() }
      if (isDecided() || signal.aborted || !this.active(pending, host)) return { admitted: false }
      if (!verdictValid(verdict)) throw new Error('Invalid or non-model admission verdict')
      if (!verdict.admit) return auditReject(verdict.reason, verdict)
      const callId = ToolCallId(pending.runId)
      const argumentsJson = JSON.stringify({ code: candidate.candidateCode, description: candidate.description })
      let allowed = false
      const dispatch = deadlineScope(signal, remainingTimeout(host, 5000))
      try {
        allowed = !isDecided() && !signal.aborted && this.active(pending, host)
          && (!host.beforeSpeculativeExecute
            || await withAbort(Promise.resolve(host.beforeSpeculativeExecute(dispatch.signal, callId)), dispatch.signal))
          && !isDecided() && !signal.aborted && this.active(pending, host)
      } catch { /* Host refresh errors fail closed and remain audit-only. */ }
      finally { dispatch.dispose() }
      if (!allowed) {
        if (!isDecided() && !signal.aborted && !racing.admissionRecorded) {
          racing.admissionRecorded = true
          const { images: _images, ...state } = observation
          recordSystem1(pending.agent.session, 'plugin:dsh-ptc-system1/admission', {
            runId: pending.runId, verdict, observation: state,
          })
          recordSystem1(pending.agent.session, 'plugin:dsh-ptc-system1/admission', {
            runId: pending.runId,
            verdict: { admit: false, actualJudgment: false, evaluator: 'host-admission', reason: 'Host denied speculative dispatch after refreshing execution gates', latencyMs: 0 },
          })
        }
        if (!pending.consumed) this.abortSpeculativeEvolution(pending.agent, pending.runId, new Error('Host denied speculative dispatch'))
        return { admitted: false }
      }
      return { admitted: true, candidate, observation, verdict, callId, argumentsJson }
    } catch (error) {
      if (isDecided() || signal.aborted) return { admitted: false }
      return auditReject(`Admission fallback: ${reasonText(error)}`)
    }
  }

  private async *raceMainAndSpeculative(
    request: GenerateOptions,
    next: () => AsyncIterable<StreamChunk>,
    racing: RacingSpeculation,
  ): AsyncIterable<StreamChunk> {
    const { pending } = racing
    const racerAController = new AbortController()
    const racerBController = new AbortController()
    const callerSignal = request.signal
    const onCallerAbort = (): void => {
      const reason = callerSignal?.reason ?? new Error('Caller aborted race')
      racerAController.abort(reason)
      racerBController.abort(reason)
      this.cleanupRacing(racing, 'Caller aborted race')
    }
    if (callerSignal) {
      if (callerSignal.aborted) {
        onCallerAbort()
        return
      }
      callerSignal.addEventListener('abort', onCallerAbort, { once: true })
    }

    const racerASignal = callerSignal
      ? AbortSignal.any([callerSignal, racerAController.signal])
      : racerAController.signal
    let racerAIterable: AsyncIterable<StreamChunk>
    if (typeof this.ctx.llm?.stream === 'function') {
      const racerARequest: GenerateOptions = { ...request, signal: racerASignal }
      if (isAgentLoopRequest(request)) markAgentLoopRequest(racerARequest)
      this.internalRaceRequests.add(racerARequest)
      racerAIterable = this.ctx.llm.stream(racerARequest)
    } else {
      racerAIterable = next()
    }
    const racerAIterator = racerAIterable[Symbol.asyncIterator]()

    const bufferedA: StreamChunk[] = []
    let racerADone = false
    let racerAError: unknown
    let racerAHasError = false
    let racerATerminalFinish: StreamChunk | undefined
    let racerBResult: RaceCandidateOutcome | undefined
    const raceState: { winner: 'A' | 'B' | undefined } = { winner: undefined }
    const winnerIs = (target: 'A' | 'B'): boolean => raceState.winner === target
    let wakeResolve: (() => void) | undefined
    const wake = (): void => { const fn = wakeResolve; wakeResolve = undefined; fn?.() }
    const waitWake = (): Promise<void> => new Promise(resolve => { wakeResolve = resolve })

    const pumpA = (async () => {
      try {
        for (;;) {
          if (winnerIs('B') || racerASignal.aborted) break
          const item = await withAbort(racerAIterator.next(), racerASignal)
          if (winnerIs('B') || racerASignal.aborted) break
          if (item.done) {
            racerADone = true
            if (raceState.winner === undefined) raceState.winner = 'A'
            wake()
            break
          }
          const chunk = item.value
          bufferedA.push(chunk)
          if (chunk.type === 'finish') {
            racerATerminalFinish = chunk
            racerADone = true
            if (chunk.reason.kind !== 'error' && chunk.reason.kind !== 'aborted') {
              if (raceState.winner === undefined) raceState.winner = 'A'
            }
            wake()
            break
          }
          if (winnerIs('A')) wake()
        }
      } catch (error) {
        if (!winnerIs('B')) {
          racerAHasError = true
          racerAError = error
          racerADone = true
          wake()
        }
      }
    })()
    void pumpA.catch(() => {})

    const raceBSignal = AbortSignal.any([
      pending.signal,
      racerBController.signal,
      ...(callerSignal ? [callerSignal] : []),
    ])
    const workB = (async () => {
      try {
        const outcome = await this.evaluateRacingCandidate(racing, raceBSignal, () => raceState.winner !== undefined)
        racerBResult = outcome
        if (outcome.admitted && raceState.winner === undefined && !raceBSignal.aborted) {
          raceState.winner = 'B'
        } else if (!outcome.admitted && raceState.winner === undefined) {
          raceState.winner = 'A'
        }
        wake()
      } catch {
        racerBResult ??= { admitted: false }
        if (raceState.winner === undefined) raceState.winner = 'A'
        wake()
      }
    })()
    void workB.catch(() => {})

    try {
      while (raceState.winner === undefined && !(racerADone && racerBResult !== undefined) && !callerSignal?.aborted) {
        await waitWake()
      }
      if (callerSignal?.aborted) return

      if (raceState.winner === 'B' && racerBResult?.admitted) {
        pending.consumed = true
        racerAController.abort(new Error('Speculative prewrite won race'))
        bufferedA.length = 0
        const closingA = racerAIterator.return?.()
        if (closingA) void closingA.catch(() => {})

        const { callId, argumentsJson, verdict, observation } = racerBResult
        const { images: _images, ...state } = observation
        if (!racing.admissionRecorded) {
          racing.admissionRecorded = true
          recordSystem1(pending.agent.session, 'plugin:dsh-ptc-system1/admission', {
            runId: pending.runId,
            verdict,
            observation: state,
          })
        }
        this.raceDispatched.set(pending.agent.id, {
          runId: pending.runId,
          callId,
          arguments: argumentsJson,
          agent: pending.agent,
        })
        recordSystem1(pending.agent.session, 'plugin:dsh-ptc-system1/execution-start', {
          runId: pending.runId,
          precedingCallId: racing.precedingCallId,
          callId,
          name: this.service.config.rootToolName,
          arguments: argumentsJson,
        })
        pending.controller.abort(new Error('Candidate consumed'))
        if (this.pending.get(pending.agent.id) === pending) this.pending.delete(pending.agent.id)

        const toolCallBlock: ToolCallBlock = {
          type: 'tool-call',
          id: callId,
          name: this.service.config.rootToolName,
          arguments: argumentsJson,
        }
        yield { type: 'block-start', index: 0, blockType: 'tool-call' }
        yield { type: 'tool-call-delta', index: 0, id: callId, name: toolCallBlock.name, argumentsDelta: argumentsJson }
        yield { type: 'block-end', index: 0, block: toolCallBlock }
        yield { type: 'finish', reason: { kind: 'tool-calls' } }
        return
      }

      raceState.winner = 'A'
      racerBController.abort(new Error('Main agent won or resumed race'))
      this.cleanupRacing(racing, 'Main agent completed before speculative candidate', true)

      let cursor = 0
      for (;;) {
        while (cursor < bufferedA.length) {
          yield bufferedA[cursor++]!
        }
        if (racerADone) break
        if (callerSignal?.aborted) break
        await waitWake()
      }
      if (racerAHasError && !racerATerminalFinish) throw racerAError
    } finally {
      callerSignal?.removeEventListener('abort', onCallerAbort)
      if (raceState.winner !== 'B') {
        racerBController.abort(new Error('Race settled'))
        this.cleanupRacing(racing, 'Race settled')
      }
      if (raceState.winner === 'B' || !racerADone) {
        racerAController.abort(new Error('Race stream closed'))
        const closingA = racerAIterator.return?.()
        if (closingA) void closingA.catch(() => {})
      }
    }
  }

  private async runWithRaceAudit(
    run: () => Promise<ToolBatchResult>,
    raceDispatchedEntry: RaceDispatchedProgram | undefined,
  ): Promise<ToolBatchResult> {
    if (!raceDispatchedEntry) return run()
    try {
      const result = await run()
      recordSystem1(raceDispatchedEntry.agent.session, 'plugin:dsh-ptc-system1/execution-end', {
        runId: raceDispatchedEntry.runId,
        callId: raceDispatchedEntry.callId,
        concluded: result.concluded,
        results: result.results.map(item => ({ callId: item.callId, content: item.result.content, isError: item.result.isError === true })),
      })
      return result
    } catch (error) {
      const partial = error instanceof ToolBatchExecutionError ? error.partial : undefined
      recordSystem1(raceDispatchedEntry.agent.session, 'plugin:dsh-ptc-system1/execution-end', {
        runId: raceDispatchedEntry.runId,
        callId: raceDispatchedEntry.callId,
        concluded: partial?.concluded ?? false,
        results: partial?.results.map(item => ({ callId: item.callId, content: item.result.content, isError: item.result.isError === true })) ?? [],
        error: reasonText(error),
      })
      throw error
    }
  }

  private async execute(executor: ToolExecutor, host: System1AdmissionHost, input: ToolBatchInput): Promise<ToolBatchResult> {
    const config = this.service.config.admission
    const code = codeOf(input, this.service.config.rootToolName)
    // Claim any matching race-won dispatch BEFORE canceling stale speculation so its
    // pre-warmed Code Evolution flight is preserved for materialize().
    let raceDispatchedEntry: RaceDispatchedProgram | undefined
    let raceChainDepth = 0
    if (input.agent && input.calls.length === 1) {
      const claimed = this.raceDispatched.get(input.agent.id)
      if (claimed && claimed.callId === input.calls[0]!.id) {
        this.raceDispatched.delete(input.agent.id)
        raceDispatchedEntry = claimed
        raceChainDepth = (this.raceChainCounts.get(input.agent.id) ?? 0) + 1
        this.raceChainCounts.set(input.agent.id, raceChainDepth)
      } else {
        this.raceChainCounts.set(input.agent.id, 0)
      }
    } else if (input.agent) {
      this.raceChainCounts.set(input.agent.id, 0)
    }
    if (input.agent) this.cancel(input.agent.id, 'Superseded by a newer root execution')
    if (!config?.enabled || this.disposed || !input.agent || !input.log || code === undefined || input.signal.aborted) {
      return this.runWithRaceAudit(() => executor.execute(input), raceDispatchedEntry)
    }
    const auditSkip = (reason: string, runId = `s1-skip-${randomUUID()}`): void => {
      recordSystem1(input.agent!.session, 'plugin:dsh-ptc-system1/admission', { runId,
        verdict: { admit: false, actualJudgment: false, evaluator: 'host-admission', reason, latencyMs: 0 } })
    }
    if (code.length > (config.maxContextChars ?? 32_768) || !host.canExecute() || host.shouldPrewrite?.(input, code) === false) {
      auditSkip('Host skipped speculation: no eligible action or insufficient execution/time budget')
      return this.runWithRaceAudit(() => executor.execute(input), raceDispatchedEntry)
    }
    const contexts: UserMessage[] = []
    let currentInput = input
    let currentCode = code
    let original: ToolBatchResult | undefined
    let concluded = false
    let pending: PendingAdmission | undefined
    let admittedDispatch: AdmittedExecutorDispatch | undefined
    let handedOffToRace = false
    try {
      for (let count = 0; ; count++) {
        const priorSummary = this.service.lastRunSummary(input.agent.id)
        const predecessorStarted = performance.now()
        const canStartPrewrite = (count + raceChainDepth) < (config.maxChainedPrograms ?? 3) && host.canExecute()
          && host.shouldPrewrite?.(currentInput, currentCode) !== false
        const codeEvolution = canStartPrewrite && hasEvolutionCompilationDirectives(currentCode)
          ? (this.ctx.get?.('codeEvolution' as never) ?? (input.agent as { ctx?: Context }).ctx?.get?.('codeEvolution' as never)) as {
              onCallMaterialized?: (
                callId: string,
                listener: (event: System1MaterializedSkillContext) => void,
              ) => () => void
            } | undefined
          : undefined
        let detachMaterialized: (() => void) | undefined
        pending = undefined
        if (canStartPrewrite && typeof codeEvolution?.onCallMaterialized === 'function') {
          const batchInput = currentInput
          const batchCode = currentCode
          const callId = batchInput.calls[0]?.id
          if (callId) {
            // When @module/@improve subagents must compile before physical execution begins,
            // launch speculative prewrite at the exact moment materialization finishes so it
            // overlaps real physical motion AND immediately sees the newly compiled/improved
            // skill catalog delta + source inside the trailing in-progress tool continuation.
            detachMaterialized = codeEvolution.onCallMaterialized(callId, event => {
              if (this.disposed || batchInput.signal.aborted || !host.canExecute() || pending !== undefined) return
              const materializedSkills = (event?.catalogDelta || event?.materializedModules?.length)
                ? event
                : undefined
              pending = this.start(batchInput, batchCode, host, performance.now(), materializedSkills)
            })
          } else {
            pending = this.start(currentInput, currentCode, host, predecessorStarted)
          }
        } else if (canStartPrewrite) {
          pending = this.start(currentInput, currentCode, host, predecessorStarted)
        }
        let result: ToolBatchResult
        try {
          const executed = admittedDispatch
            ? await admittedDispatch.execute()
            : count === 0 && raceDispatchedEntry
              ? await this.runWithRaceAudit(() => executor.execute(currentInput), raceDispatchedEntry)
              : await executor.execute(currentInput)
          if (!executed) {
            const callId = admittedDispatch!.callId
            recordSystem1(input.agent.session, 'plugin:dsh-ptc-system1/execution-end', { runId: callId, callId,
              concluded: false, results: [], error: 'Speculative dispatch revoked or changed before submission' })
            break
          }
          result = executed
        }
        catch (error) {
          if (!original) throw error
          const partial = error instanceof ToolBatchExecutionError ? error.partial : undefined
          recordSystem1(input.agent.session, 'plugin:dsh-ptc-system1/execution-end', {
            runId: currentInput.calls[0]!.id, callId: currentInput.calls[0]!.id, concluded: partial?.concluded ?? false,
            results: partial?.results.map(item => ({ callId: item.callId, content: item.result.content, isError: item.result.isError === true })) ?? [],
            error: reasonText(error),
          })
          throw new ToolBatchExecutionError(error, { ...original, concluded,
            additionalContexts: [...original.additionalContexts, ...contexts, ...(partial?.additionalContexts ?? [])] })
        }
        finally {
          detachMaterialized?.()
          detachMaterialized = undefined
        }
        const predecessorCompleted = performance.now()
        if (!original) original = result
        else {
          recordSystem1(input.agent.session, 'plugin:dsh-ptc-system1/execution-end', { runId: currentInput.calls[0]!.id, callId: currentInput.calls[0]!.id,
            concluded: result.concluded, results: result.results.map(item => ({ callId: item.callId, content: item.result.content, isError: item.result.isError === true })),
          })
          contexts.push(createUserMessage({
            source: { kind: 'system1-admission', runId: currentInput.calls[0]!.id, form: 'notice', summary: 'Admitted speculative program executed through the canonical PTC executor' },
            content: [{ type: 'text', text: `[System 1 Admission]\nExecuted the following admitted program, not a new main-model tool call:\n${currentCode}` },
              ...result.results.flatMap(item => [...item.result.content])],
          }), ...result.additionalContexts)
        }
        concluded ||= result.concluded
        if (!pending) break
        const summary = this.service.lastRunSummary(input.agent.id)
        const externallyCanceled = pending.externalCancelReason !== undefined || input.signal.aborted
          || this.disposed || this.pending.get(pending.agent.id) !== pending || !host.canExecute()
        const earlyMismatch = pending.earlyRunId !== undefined && summary?.runId !== pending.earlyRunId
        if (result.concluded || result.results.some(item => item.result.isError) || !summary || summary === priorSummary
          || summary.stoppedEarly || externallyCanceled || earlyMismatch
          || (!pending.earlyDecision && !this.active(pending, host))) {
          const reason = pending.externalCancelReason ?? pending.reason ?? (result.concluded ? 'Previous program finished the turn' : summary?.stoppedEarly
            ? summary.stopReason ?? 'Previous program stopped early' : 'Previous program failed or its run summary is unavailable')
          pending.reason ??= reason
          pending.controller.abort(new Error(reason))
          this.abortSpeculativeEvolution(input.agent, pending.runId, new Error(reason))
          if (pending.earlyDecision) await pending.earlyDecision.catch(() => {})
          recordSystem1(input.agent.session, 'plugin:dsh-ptc-system1/admission', {
            runId: pending.runId,
            verdict: { admit: false, reason, actualJudgment: false, evaluator: 'host-admission', latencyMs: 0 },
          })
          break
        }
        // Speculative Race Path: predecessor finished cleanly while the prewriter is still
        // in flight. Do NOT abort the prewriter and do NOT stall returning the tool result;
        // capture fresh post-observation immediately and race the prewriter against the
        // Main Agent's next llm/stream turn.
        if (this.shouldRaceWithMainAgent(input.agent.session.id) && pending.outcome === undefined && !pending.earlyDecision) {
          const captureScope = deadlineScope(pending.signal, remainingTimeout(host, this.service.config.observation?.captureTimeoutMs ?? 2000))
          const observationPromise = withAbort(
            Promise.resolve().then(() => this.service.capturePostObservation(captureScope.signal)),
            captureScope.signal,
          ).finally(() => captureScope.dispose())
          void observationPromise.catch(() => {})
          this.racing.set(input.agent.session.id, {
            pending,
            host,
            summary,
            precedingCallId: currentInput.calls[0]!.id,
            completedAt: predecessorCompleted,
            observationPromise,
            admissionRecorded: false,
          })
          handedOffToRace = true
          break
        }
        // Fast Path: prewriter already settled before program end (or race mode is inactive).
        let decision: AdmissionDecision
        if (pending.earlyDecision) {
          decision = await pending.earlyDecision
          if (decision.verdict.admit && (pending.externalCancelReason !== undefined || !this.active(pending, host))) {
            const reason = pending.externalCancelReason ?? pending.reason ?? 'Stale or canceled admission'
            decision = {
              ...(decision.observation ? { observation: decision.observation } : {}),
              verdict: { admit: false, reason: reason.slice(0, MAX_REASON_CHARS), actualJudgment: false, evaluator: 'host-admission', latencyMs: decision.verdict.latencyMs },
            }
          }
        } else decision = await this.decide(pending, host, summary, predecessorCompleted, predecessorCompleted - predecessorStarted)
        const { observation, verdict, candidate } = decision
        const { images: _images, ...state } = observation ?? {}
        recordSystem1(input.agent.session, 'plugin:dsh-ptc-system1/admission', { runId: pending.runId, verdict, ...(observation ? { observation: state } : {}) })
        if (!verdict.admit || !candidate) {
          this.abortSpeculativeEvolution(input.agent, pending.runId, new Error(verdict.reason))
          if (shouldNotifyDenial(verdict)) contexts.push(await this.notice(pending, verdict.reason, observation))
          break
        }
        const callId = ToolCallId(pending.runId)
        const argumentsJson = JSON.stringify({ code: candidate.candidateCode, description: candidate.description })
        const candidateInput: ToolBatchInput = { calls: [{ type: 'tool-call', id: callId, name: this.service.config.rootToolName, arguments: argumentsJson }],
          agent: input.agent, signal: input.signal, ...(input.toolSet ? { toolSet: input.toolSet } : {}), maxParallelToolCalls: 1 }
        if (host.isActionProgram?.(candidate.candidateCode) === false) {
          this.abortSpeculativeEvolution(input.agent, pending.runId, new Error('Host skipped a non-action candidate'))
          auditSkip('Host skipped a non-action candidate', pending.runId)
          break
        }
        let allowed = false
        const dispatch = deadlineScope(pending.signal, remainingTimeout(host, 5000))
        try {
          allowed = this.active(pending, host) && (!host.beforeSpeculativeExecute
            || await withAbort(Promise.resolve(host.beforeSpeculativeExecute(dispatch.signal, callId)), dispatch.signal))
            && this.active(pending, host)
        } catch { /* Host refresh errors fail closed and remain audit-only. */ }
        finally { dispatch.dispose() }
        if (!allowed) {
          this.abortSpeculativeEvolution(input.agent, pending.runId, new Error('Host denied speculative dispatch'))
          auditSkip('Host denied speculative dispatch after refreshing execution gates', pending.runId)
          break
        }
        // A synchronous session observer may cancel during execution-start.
        // Register the grant first so that cancellation cannot be lost.
        pending.consumed = true
        admittedDispatch = admittedExecutorPrograms(this.service).prepare(executor, candidateInput)
        recordSystem1(input.agent.session, 'plugin:dsh-ptc-system1/execution-start', { runId: pending.runId, precedingCallId: currentInput.calls[0]!.id,
          callId, name: this.service.config.rootToolName, arguments: argumentsJson,
        })
        pending.controller.abort(new Error('Candidate consumed'))
        this.pending.delete(input.agent.id)
        // The SDK explicitly supports agent-owned batches outside model responses. Deliberately omit log.
        currentInput = candidateInput
        currentCode = candidate.candidateCode
      }
      return { ...original!, concluded, additionalContexts: [...original!.additionalContexts, ...contexts] }
    } finally {
      admittedDispatch?.dispose()
      if (pending && !handedOffToRace) {
        pending.controller.abort(new Error('Admission scope settled'))
        if (!pending.consumed) this.abortSpeculativeEvolution(input.agent, pending.runId, new Error('Admission scope settled'))
        if (this.pending.get(input.agent.id) === pending) this.pending.delete(input.agent.id)
        if (pending.earlyDecision) await pending.earlyDecision.catch(() => {})
        await pending.candidate
      }
    }
  }
}
