import { randomUUID } from 'node:crypto'
import type { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import { createUserMessage, ToolCallId } from '@deepseek-ai/dsh-llm'
import type { ContentBlock, UserMessage } from '@deepseek-ai/dsh-llm'
import type { ToolBatchInput, ToolBatchResult, ToolExecutor } from '@deepseek-ai/dsh-tools'
import { ToolBatchExecutionError } from '@deepseek-ai/dsh-tools'
import { recordSystem1 } from './audit.js'
import { withAbort } from './inference.js'
import { deadlineScope, ReadOnlySystem1Prewriter, validateCandidate } from './prewriter.js'
import { MAX_REASON_CHARS } from './types.js'
import type { PtcSystem1Service, System1AdmissionHost, System1AdmissionVerdict, System1Candidate, System1Observation, System1Prewriter, System1RunSummary } from './types.js'

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    'system1-admission': { kind: 'system1-admission'; runId: string; form: 'notice'; summary: string }
  }
}

declare module '@deepseek-ai/dsh-session' {
  interface PluginRecordMap {
    'plugin:dsh-ptc-system1/prewrite-start': { runId: string; precedingCallId: string; currentCode: string }
    'plugin:dsh-ptc-system1/prewrite-end': { runId: string; candidate?: System1Candidate; reason?: string; latencyMs: number }
    'plugin:dsh-ptc-system1/admission': { runId: string; verdict: System1AdmissionVerdict; observation?: Omit<System1Observation, 'images'> }
    'plugin:dsh-ptc-system1/execution-start': { runId: string; precedingCallId: string; callId: string; name: string; arguments: string }
    'plugin:dsh-ptc-system1/execution-end': { runId: string; callId: string; concluded: boolean; results: readonly { callId: string; content: readonly ContentBlock[]; isError: boolean }[]; error?: string }
  }
}

interface PendingAdmission {
  readonly runId: string
  readonly agent: Agent
  readonly controller: AbortController
  readonly signal: AbortSignal
  readonly candidate: Promise<System1Candidate | undefined>
  reason?: string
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

/** Prefer complete sections. A long API reference between the interface preamble
 * and the operator task must not evict either endpoint or the newest tool evidence. */
function excerpt(text: string, limit: number): string {
  if (text.length <= limit) return text
  const marker = '\n[... omitted ...]\n'
  if (limit <= marker.length) return limit > 0 ? text.slice(-limit) : ''
  const available = limit - marker.length, head = Math.floor(available / 3)
  return text.slice(0, head) + marker + text.slice(-(available - head))
}

function quotedContext(agent: Agent, host: System1AdmissionHost, maxChars: number): string {
  const messages = agent.session.deriveMessages()
  const first = messages.findIndex(msg => msg.role === 'user')
  const initial = first < 0 ? '' : messages[first]!.content.filter(b => b.type === 'text').map(b => b.text).join('\n')
  const hostText = host.prewriteContext ?? ''
  const task = initial || hostText
  const api = initial && hostText !== initial ? hostText : ''
  const labels = ['TASK AT SUBMISSION:\n', '\nRECENT EVIDENCE:\n', '\nHOST INTERFACE:\n'] as const
  const budget = maxChars - labels.reduce((n, label) => n + label.length, 0)
  if (budget <= 0) return excerpt(task, maxChars)
  const recent: string[] = []
  let room = Math.floor(budget / 3)
  for (let i = messages.length - 1; i > first && room > 0; i--) {
    const message = messages[i]!
    if (message.role === 'system' || message.role === 'developer') continue
    const text = message.content.filter(b => b.type === 'text').map(b => b.text).join('\n')
    if (!text) continue
    const entry = excerpt(`${message.role}: ${text}`, room)
    recent.unshift(entry)
    room -= entry.length + 1
  }
  const updates = recent.join('\n'), left = budget - updates.length
  const binding = excerpt(api, Math.min(Math.floor(budget / 4), left))
  return labels[0] + excerpt(task, left - binding.length) + labels[1] + updates + labels[2] + binding
}

function verdictValid(verdict: System1AdmissionVerdict): boolean {
  return typeof verdict.admit === 'boolean' && typeof verdict.actualJudgment === 'boolean'
    && typeof verdict.reason === 'string' && !!verdict.reason.trim() && verdict.reason.length <= MAX_REASON_CHARS
    && typeof verdict.evaluator === 'string' && !!verdict.evaluator
    && Number.isFinite(verdict.latencyMs) && verdict.latencyMs >= 0
    && (!verdict.admit || verdict.actualJudgment)
}

function remainingTimeout(host: System1AdmissionHost, configured: number): number {
  const remaining = host.remainingTimeMs?.() ?? configured
  return Number.isFinite(remaining) ? Math.max(0, Math.min(configured, remaining)) : 0
}

/** Owns at most one speculation per Agent; never races cancellation against physical execution. */
export class System1AdmissionCoordinator {
  private readonly pending = new Map<string, PendingAdmission>()
  private prewriter: System1Prewriter
  private disposed = false

  constructor(private readonly ctx: Context, private readonly service: PtcSystem1Service) {
    this.prewriter = new ReadOnlySystem1Prewriter(ctx, service.config.admission)
  }

  setPrewriter(prewriter: System1Prewriter): void { this.prewriter = prewriter }

  cancel(agentId: string, reason: string): void {
    const pending = this.pending.get(agentId)
    if (!pending) return
    pending.reason ??= reason
    pending.controller.abort(new Error(reason))
  }

  dispose(): void {
    this.disposed = true
    for (const id of this.pending.keys()) this.cancel(id, 'System 1 admission disposed')
    this.pending.clear()
  }

  wrapExecutor(executor: ToolExecutor, host: System1AdmissionHost): ToolExecutor {
    return {
      ...(executor.sections ? { sections: executor.sections } : {}),
      describe: tools => executor.describe(tools),
      execute: input => this.execute(executor, host, input),
    }
  }

  private start(input: ToolBatchInput, code: string, host: System1AdmissionHost): PendingAdmission {
    const agent = input.agent!
    this.cancel(agent.id, 'Superseded by a newer root execution')
    const controller = new AbortController()
    const signal = AbortSignal.any([input.signal, controller.signal])
    const runId = `s1-prefetch-${randomUUID()}`
    const started = performance.now()
    recordSystem1(agent.session, 'plugin:dsh-ptc-system1/prewrite-start', { runId, precedingCallId: input.calls[0]!.id, currentCode: code })
    const author = deadlineScope(signal, remainingTimeout(host, this.service.config.admission?.prewriteTimeoutMs ?? 15_000))
    const authorSignal = author.signal
    // Store before invoking the author; cancellation hooks can fire synchronously during inference preparation.
    const deferred = Promise.withResolvers<System1Candidate | undefined>()
    const pending: PendingAdmission = { runId, agent, controller, signal, candidate: deferred.promise }
    this.pending.set(agent.id, pending)
    const work = (async () => {
      try {
        authorSignal.throwIfAborted()
        const raw = await withAbort(this.prewriter.prewrite({ runId, currentCode: code,
          context: quotedContext(agent, host, this.service.config.admission?.maxContextChars ?? 32_768), agent, signal: authorSignal,
        }), authorSignal)
        authorSignal.throwIfAborted()
        if (this.pending.get(agent.id) !== pending) throw new Error('Stale speculative result')
        const candidate = raw === undefined ? undefined : validateCandidate(raw, this.service.config.admission?.maxCandidateChars ?? 16_384)
        recordSystem1(agent.session, 'plugin:dsh-ptc-system1/prewrite-end', { runId, ...(candidate ? { candidate } : { reason: 'Author declined to propose a next program' }), latencyMs: performance.now() - started })
        deferred.resolve(candidate)
      } catch (error) {
        pending.reason ??= reasonText(error)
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
      content: [{ type: 'text', text: `[System 1 Admission]\n${reason}${observation ? `\nActual post-state: ${JSON.stringify({ ...observation, images: undefined })}` : ''}` }, ...parts],
    })
  }

  private async decide(pending: PendingAdmission, host: System1AdmissionHost, summary: System1RunSummary): Promise<AdmissionDecision> {
    const started = performance.now()
    let observation: System1Observation | undefined
    const reject = (reason: string): AdmissionDecision => ({
      ...(observation ? { observation } : {}),
      verdict: { admit: false, reason: reason.slice(0, MAX_REASON_CHARS), actualJudgment: false, evaluator: 'host-admission', latencyMs: performance.now() - started },
    })
    try {
      if (!this.active(pending, host)) return reject(pending.reason ?? 'Host execution is no longer active')
      const capture = deadlineScope(pending.signal, remainingTimeout(host, this.service.config.observation?.captureTimeoutMs ?? 2000))
      const wait = deadlineScope(pending.signal, remainingTimeout(host, this.service.config.admission?.candidateWaitMs ?? 2000))
      const [candidateResult, observationResult] = await Promise.allSettled([
        withAbort(pending.candidate, wait.signal),
        withAbort(Promise.resolve().then(() => this.service.capturePostObservation(capture.signal)), capture.signal),
      ]).finally(() => { capture.dispose(); wait.dispose() })
      if (observationResult.status === 'fulfilled') observation = observationResult.value
      else throw observationResult.reason
      if (candidateResult.status === 'rejected') throw candidateResult.reason
      const candidate = candidateResult.value
      if (!this.active(pending, host)) return reject(pending.reason ?? 'Stale or canceled admission')
      if (!candidate) return reject(pending.reason ?? 'No speculative candidate is available')
      if (!observation || observation.captureError || observation.terminal) return reject(observation?.captureError ?? (observation?.terminal ? 'Backend is terminal' : 'No final observation is available'))
      if (observation.state === undefined || observation.state === null) return reject('No final state is available; admission requires fresh evidence')
      const last = summary.steps.at(-1)?.observation
      if (last?.program !== undefined && observation.program !== last.program
        || last?.sequence !== undefined && (observation.sequence === undefined || observation.sequence < last.sequence)) {
        return reject('Final observation has a stale program or sequence identity')
      }
      const evaluator = this.service.getEvaluator()
      if (!evaluator.evaluateAdmission) return reject('Configured System 1 evaluator does not implement admission')
      const scope = deadlineScope(pending.signal, remainingTimeout(host, this.service.config.admission?.evaluateTimeoutMs ?? 5000))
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
      return reject(`Admission fallback: ${reasonText(error)}`)
    }
  }

  private async execute(executor: ToolExecutor, host: System1AdmissionHost, input: ToolBatchInput): Promise<ToolBatchResult> {
    const config = this.service.config.admission
    const code = codeOf(input, this.service.config.rootToolName)
    if (input.agent) this.cancel(input.agent.id, 'Superseded by a newer root execution')
    if (!config?.enabled || this.disposed || !input.agent || !input.log || code === undefined || input.signal.aborted) return executor.execute(input)
    const auditSkip = (reason: string, runId = `s1-skip-${randomUUID()}`): void => {
      recordSystem1(input.agent!.session, 'plugin:dsh-ptc-system1/admission', { runId,
        verdict: { admit: false, actualJudgment: false, evaluator: 'host-admission', reason, latencyMs: 0 } })
    }
    if (code.length > (config.maxContextChars ?? 32_768) || !host.canExecute() || host.shouldPrewrite?.(input, code) === false) {
      auditSkip('Host skipped speculation: no eligible action or insufficient execution/time budget')
      return executor.execute(input)
    }
    const contexts: UserMessage[] = []
    let currentInput = input
    let currentCode = code
    let original: ToolBatchResult | undefined
    let concluded = false
    let pending: PendingAdmission | undefined
    try {
      for (let count = 0; ; count++) {
        const priorSummary = this.service.lastRunSummary(input.agent.id)
        pending = count < (config.maxChainedPrograms ?? 1) && host.canExecute()
          && host.shouldPrewrite?.(currentInput, currentCode) !== false ? this.start(currentInput, currentCode, host) : undefined
        let result: ToolBatchResult
        try { result = await executor.execute(currentInput) }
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
        let decision: AdmissionDecision
        if (result.concluded || result.results.some(item => item.result.isError) || !summary || summary === priorSummary || summary.stoppedEarly || !this.active(pending, host)) {
          const reason = pending.reason ?? (result.concluded ? 'Previous program finished the turn' : summary?.stoppedEarly
            ? summary.stopReason ?? 'Previous program stopped early' : 'Previous program failed or its run summary is unavailable')
          pending.reason ??= reason
          pending.controller.abort(new Error(reason))
          decision = { verdict: { admit: false, reason, actualJudgment: false, evaluator: 'host-admission', latencyMs: 0 } }
        } else decision = await this.decide(pending, host, summary)
        const { observation, verdict, candidate } = decision
        const { images: _images, ...state } = observation ?? {}
        recordSystem1(input.agent.session, 'plugin:dsh-ptc-system1/admission', { runId: pending.runId, verdict, ...(observation ? { observation: state } : {}) })
        if (!verdict.admit || !candidate) {
          if (verdict.actualJudgment && !verdict.admit) contexts.push(await this.notice(pending, verdict.reason, observation))
          break
        }
        const callId = ToolCallId(pending.runId)
        const argumentsJson = JSON.stringify({ code: candidate.candidateCode, description: candidate.description })
        const candidateInput: ToolBatchInput = { calls: [{ type: 'tool-call', id: callId, name: this.service.config.rootToolName, arguments: argumentsJson }],
          agent: input.agent, signal: input.signal, ...(input.toolSet ? { toolSet: input.toolSet } : {}), maxParallelToolCalls: 1 }
        if (host.isActionProgram?.(candidate.candidateCode) === false) {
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
        if (!allowed) { auditSkip('Host denied speculative dispatch after refreshing execution gates', pending.runId); break }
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
      if (pending) {
        pending.controller.abort(new Error('Admission scope settled'))
        if (this.pending.get(input.agent.id) === pending) this.pending.delete(input.agent.id)
        await pending.candidate
      }
    }
  }
}
