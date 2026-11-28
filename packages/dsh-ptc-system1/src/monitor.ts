import { randomUUID } from 'node:crypto'
import type { Context } from '@deepseek-ai/cordis'
import type { Agent } from '@deepseek-ai/dsh-agent'
import type { ContentBlock } from '@deepseek-ai/dsh-llm'
import type { ToolDispatchExecution, ToolExecutionResult, ToolRunContext } from '@deepseek-ai/dsh-tools'
import { MAX_REASON_CHARS } from './types.js'
import { withAbort } from './inference.js'
import { admittedExecutorPrograms, executionOwner } from './executor-program.js'
import { isRaceModeActive, notifyProgramBodyCompleted } from './admission.js'
import type {
  MonitoredActionSpec,
  PtcSystem1Service,
  System1ActionStep,
  System1EvaluateInput,
  System1Observation,
  System1RunSummary,
  System1Verdict,
} from './types.js'

export class System1StopError extends Error {
  readonly verdict: System1Verdict
  constructor(verdict: System1Verdict) {
    super(`Stopped by System 1 monitor at step ${verdict.stepIndex} (${verdict.toolName}): ${verdict.reason}`)
    this.name = 'System1StopError'
    this.verdict = verdict
  }
}

function extractResultText(result: Readonly<ToolExecutionResult>): string {
  return result.content
    .filter(block => block.type === 'text')
    .map(block => block.text)
    .join('\n')
}

function contentKey(block: ContentBlock): string {
  if (block.type === 'text') return `text:${block.text}`
  if (block.type === 'image' && block.attachment?.attachmentId) return JSON.stringify(['image', block.attachment.attachmentId, block.attachment.name ?? ''])
  return JSON.stringify(block)
}

/**
 * Owns async System 1 evaluations for a single root `run_code` invocation.
 * Step judgments run concurrently with subsequent program steps; the first
 * `stop=true` verdict latches synchronously, blocks further sub-calls in
 * `tools/pre-execute`, and hard-aborts the running PTC program via AbortSignal.
 */
export class RunMonitorScope {
  readonly runId: string
  readonly abortController = new AbortController()
  readonly steps: System1ActionStep[] = []
  readonly verdicts: System1Verdict[] = []
  readonly errors: string[] = []
  private readonly inFlight = new Set<Promise<void>>()
  private readonly recordedCalls = new Set<symbol>()
  private readonly evalAbort = new AbortController()
  private settled = false
  private detached = false
  private readonly session: Agent['session']
  stopLatched = false
  stopReason: string | null = null
  stopActualJudgment = false
  latestStopObservation: System1Observation | undefined

  constructor(
    private readonly service: PtcSystem1Service,
    private readonly agent: Agent,
    private readonly parentSignal: AbortSignal,
    private readonly executorProgram?: () => System1EvaluateInput['executorProgram'],
  ) {
    this.runId = `s1-${randomUUID()}`
    this.session = agent.session
  }

  owns(agent: Agent): boolean {
    return executionOwner(agent) === executionOwner(this.agent)
      && executionOwner(agent.session) === executionOwner(this.session)
  }

  get signal(): AbortSignal {
    return this.abortController.signal
  }

  latchStop(verdict: System1Verdict, observation?: System1Observation): void {
    if (this.stopLatched) return
    this.stopLatched = true
    this.stopReason = verdict.reason
    this.stopActualJudgment = verdict.actualJudgment
    if (observation) this.latestStopObservation = observation
    if (!this.detached || this.service.lastRunSummary(this.agent.id)?.runId === this.runId) {
      this.service.cancelAdmission?.(this.agent.id, verdict.reason)
    }
    const reason = new System1StopError(verdict)
    this.abortController.abort(reason)
    this.evalAbort.abort(reason)
  }

  private fallbackStop(stepIndex: number, toolName: string, message: string, observation?: System1Observation, evaluator = 'observation-capture'): void {
    if (!this.service.config.failClosed || this.stopLatched || this.parentSignal.aborted || this.detached) return
    const verdict: System1Verdict = {
      stepIndex, toolName, stop: true, replan: true,
      reason: `System 1 monitor fallback stop: ${message}`.slice(0, MAX_REASON_CHARS),
      actualJudgment: false, evaluator,
    }
    this.verdicts.push(verdict)
    this.latchStop(verdict, observation)
  }

  async recordStepAndEvaluate(
    spec: MonitoredActionSpec,
    exec: ToolRunContext,
    args: Record<string, unknown>,
    result: Readonly<ToolExecutionResult>,
  ): Promise<void> {
    if (this.settled || this.stopLatched || this.parentSignal.aborted || this.recordedCalls.has(exec.token)) return
    this.recordedCalls.add(exec.token)
    const stepIndex = this.steps.length + 1
    const previousSteps = [...this.steps]
    const baseStep: System1ActionStep = {
      stepIndex,
      toolName: exec.name,
      actionKind: spec.actionKind ?? spec.toolName,
      owner: spec.owner,
      args,
      resultText: extractResultText(result),
      isError: result.isError === true,
      completedAtMs: Date.now(),
    }
    this.steps.push(baseStep)

    const evalSignal = AbortSignal.any([
      this.parentSignal,
      this.evalAbort.signal,
      AbortSignal.timeout(this.service.config.evaluateTimeoutMs),
    ])
    let observation: System1Observation | undefined
    if (spec.captureObservation) {
      try {
        evalSignal.throwIfAborted()
        observation = await withAbort(spec.captureObservation({ exec, toolName: exec.name, args, result, signal: evalSignal }), evalSignal)
        if (!observation) observation = { note: 'Observation capture returned no evidence', captureError: 'Observation capture returned no evidence' }
      } catch (error) {
        if (this.parentSignal.aborted || this.evalAbort.signal.aborted) return
        const diagnostic = error instanceof Error ? error.message : String(error)
        observation = { note: diagnostic, captureError: diagnostic }
      }
    }
    const stepWithObs: System1ActionStep = observation ? { ...baseStep, observation } : baseStep
    // The run summary/prior-step list is metadata only. Images belong to active inference,
    // the bounded episode history, or the one latched stop observation.
    this.steps[stepIndex - 1] = observation ? { ...baseStep, observation: { ...observation, images: undefined } } : baseStep
    if (observation?.captureError) {
      this.errors.push(`Observation capture failed at step ${stepIndex}: ${observation.captureError}`)
      this.fallbackStop(stepIndex, exec.name, observation.captureError, observation)
    }
    if (this.stopLatched || this.parentSignal.aborted || this.evalAbort.signal.aborted) return
    // Capture is ordered with action completion; only inference overlaps the next primitive.
    while (this.inFlight.size >= this.service.config.maxInFlight) {
      await Promise.race(this.inFlight)
      if (this.stopLatched || this.parentSignal.aborted || this.evalAbort.signal.aborted) return
    }
    const evaluator = this.service.getEvaluator()
    const task = (async () => {
      try {
        evalSignal.throwIfAborted()
        const executorProgram = this.executorProgram?.()
        const raw = await withAbort(evaluator.evaluate({
          runId: this.runId,
          step: stepWithObs,
          previousSteps,
          monitoredSpec: spec,
          agent: this.agent,
          signal: evalSignal,
          policy: this.service.config.policy,
          recentJudgments: this.service.recentJudgments?.(this.agent.id) ?? [],
          ...(executorProgram ? { executorProgram } : {}),
        }), evalSignal)
        if (this.stopLatched || this.parentSignal.aborted || this.evalAbort.signal.aborted) return
        const verdict: System1Verdict = { ...raw, stepIndex, toolName: exec.name, evaluator: evaluator.name }
        this.verdicts.push(verdict)
        this.service.recordJudgment?.(this.agent.id, { ...stepWithObs, runId: this.runId, verdict, rawDecision: verdict.rawDecision })
        if (verdict.stop) this.latchStop(verdict, observation)
      } catch (error) {
        if (this.parentSignal.aborted || this.evalAbort.signal.aborted) return
        const msg = error instanceof Error ? error.message : String(error)
        this.errors.push(`System 1 evaluation failed at step ${stepIndex} (${exec.name}): ${msg}`)
        this.fallbackStop(stepIndex, exec.name, msg, observation, evaluator.name)
      }
    })()
    this.inFlight.add(task)
    void task.finally(() => this.inFlight.delete(task))
  }

  hasInFlight(): boolean {
    return this.inFlight.size > 0
  }

  async settle(): Promise<System1RunSummary> {
    if (!this.settled) {
      this.settled = true
      while (this.inFlight.size) await Promise.all(this.inFlight)
    }
    return this.summary()
  }

  /**
   * Wait up to `timeoutMs` for in-flight post-body monitor calls to finish; if
   * still pending in live race mode, detach them to settle cleanly in the
   * background so Main LLM / Admission can start without multi-second stalls.
   */
  async settleBounded(
    timeoutMs: number,
    onSettled?: (summary: System1RunSummary) => void,
  ): Promise<{ summary: System1RunSummary; settled: boolean }> {
    if (this.settled || !this.inFlight.size) {
      return { summary: await this.settle(), settled: true }
    }
    this.settled = true
    const drain = (async () => {
      while (this.inFlight.size) await Promise.all(this.inFlight)
      return this.summary()
    })()
    let timer: ReturnType<typeof setTimeout> | undefined
    const race = timeoutMs <= 0
      ? 'timeout' as const
      : await Promise.race([
          drain.then(() => 'done' as const),
          new Promise<'timeout'>(resolve => {
            timer = setTimeout(() => resolve('timeout'), timeoutMs)
            timer.unref?.()
          }),
        ])
    if (timer !== undefined) clearTimeout(timer)
    if (race === 'done') {
      return { summary: await drain, settled: true }
    }
    this.detached = true
    void drain.then(finalSummary => {
      onSettled?.(finalSummary)
    }).catch(() => {})
    return { summary: this.summary(), settled: false }
  }

  cancelPending(): void {
    this.service.cancelAdmission?.(this.agent.id, 'System 1 monitor scope disposed')
    this.evalAbort.abort(new Error('System 1 monitor scope disposed'))
  }

  summary(): System1RunSummary {
    return {
      runId: this.runId,
      stoppedEarly: this.stopLatched,
      stopReason: this.stopReason,
      actualJudgment: this.stopActualJudgment,
      steps: [...this.steps],
      verdicts: [...this.verdicts],
      errors: [...this.errors],
    }
  }

  formatFeedbackBlock(): string | null {
    if (!this.steps.length && !this.stopLatched && !this.errors.length) return null
    const lines: string[] = ['[System 1 Monitor]']
    if (this.stopLatched) {
      lines.push(`status: stopped_early (actual_judgment=${this.stopActualJudgment})`)
      lines.push(`stop_reason: ${this.stopReason}`)
      lines.push(`recovery_guidance: Only the remaining primitives of this ${this.service.config.rootToolName ?? 'run_code'} invocation were interrupted so you can inspect the fresh post-state and camera views and replan/recover immediately. The episode is still active; do NOT treat stopped_early as a fatal episode termination or give up as "stuck" unless physical recovery is genuinely impossible after checking the current state.`)
    } else {
      lines.push('status: ok')
    }
    lines.push(`monitored_steps: ${this.steps.length}`)
    for (const v of this.verdicts) {
      lines.push(`- step ${v.stepIndex} (${v.toolName}): stop=${v.stop} actual=${v.actualJudgment} reason=${v.reason}`)
    }
    if (this.latestStopObservation?.state !== undefined) {
      lines.push(`latest_observation: ${JSON.stringify(this.latestStopObservation.state)}`)
    }
    if (this.latestStopObservation?.note) lines.push(`observation_note: ${this.latestStopObservation.note}`)
    for (const error of this.errors) lines.push(`diagnostic: ${error}`)
    return lines.join('\n')
  }
}

/**
 * Wire `tools/execute`, `tools/pre-execute`, and `tools/post-execute` on a Cordis scope.
 * Adds zero model-visible tools so strict tool-surface assertions remain intact.
 */
export function installSystem1Hooks(scope: Context, service: PtcSystem1Service, owner: Pick<Context, 'attachments'>): () => void {
  const activeRuns = new Set<RunMonitorScope>()
  const backgroundRuns = new Set<RunMonitorScope>()
  const runsByToken = new WeakMap<symbol, RunMonitorScope>()
  const rootTool = service.config.rootToolName
  const parentRun = (exec: ToolDispatchExecution): RunMonitorScope | undefined => {
    const run = exec.parent === undefined ? undefined : runsByToken.get(exec.parent)
    return run && activeRuns.has(run) && exec.agent && run.owns(exec.agent) ? run : undefined
  }

  const offExecute = scope.on('tools/execute', async (exec, next) => {
    if (exec.parent !== undefined) {
      const run = parentRun(exec)
      if (run) runsByToken.set(exec.token, run)
      return next()
    }
    if (exec.name !== rootTool || !exec.agent) {
      return next()
    }
    const agentId = exec.agent.id
    const originalSignal = exec.signal
    const run = new RunMonitorScope(service, exec.agent, originalSignal, admittedExecutorPrograms(service).capture(exec))
    activeRuns.add(run)
    runsByToken.set(exec.token, run)
    const mutableExec = exec as { signal: AbortSignal }
    mutableExec.signal = AbortSignal.any([originalSignal, run.signal])
    let bodySucceeded = false
    let bodyResult: ToolExecutionResult | undefined
    try {
      bodyResult = await next()
      bodySucceeded = true
      return bodyResult
    } finally {
      mutableExec.signal = originalSignal
      try {
        const cleanBodyExit = Boolean(
          bodySucceeded
          && bodyResult
          && !bodyResult.isError
          && !run.stopLatched
          && !originalSignal.aborted,
        )
        if (
          cleanBodyExit
          && typeof exec.callId === 'string'
          && exec.callId.length > 0
          && run.hasInFlight()
        ) {
          notifyProgramBodyCompleted(service, {
            agent: exec.agent,
            callId: exec.callId,
            summary: run.summary(),
            completedAt: performance.now(),
          })
        }
        const sessionId = exec.agent.session ? String(exec.agent.session.id) : ''
        if (cleanBodyExit && run.hasInFlight() && sessionId && isRaceModeActive(service, sessionId)) {
          const graceMs = service.config.postBodySettleMs ?? 150
          const { summary, settled } = await run.settleBounded(graceMs, finalSummary => {
            backgroundRuns.delete(run)
            if (service.lastRunSummary(agentId)?.runId === run.runId) {
              service.recordRunSummary(agentId, finalSummary)
            }
          })
          if (!settled) backgroundRuns.add(run)
          service.recordRunSummary(agentId, summary)
        } else {
          const summary = await run.settle()
          service.recordRunSummary(agentId, summary)
        }
      } finally {
        activeRuns.delete(run)
      }
    }
  }, { prepend: true })

  const offPreExecute = scope.on('tools/pre-execute', async (exec, next) => {
    if (exec.parent !== undefined && exec.agent) {
      const run = parentRun(exec)
      if (run?.stopLatched) {
        return {
          kind: 'deny',
          reason: `Execution stopped by System 1 monitor: ${run.stopReason ?? 'replan required'}`,
        }
      }
    }
    return next()
  })

  const offPostExecute = scope.on('tools/post-execute', async (exec, result, next) => {
    if (exec.parent !== undefined && exec.agent) {
      const decision = await next()
      const run = parentRun(exec)
      if (decision.kind === 'accept' && run && !run.stopLatched) {
        const args = (exec.arguments && typeof exec.arguments === 'object' && !Array.isArray(exec.arguments)
          ? exec.arguments
          : {}) as Record<string, unknown>
        const spec = service.matchAction(exec.name, args)
        const context = { exec: exec as ToolRunContext, toolName: exec.name, args, result, signal: exec.signal }
        if (spec && (!spec.isAction || spec.isAction(context))) {
          await run.recordStepAndEvaluate(spec, exec as ToolRunContext, args, result)
        }
      }
      return decision
    }
    if (exec.name !== rootTool || exec.parent !== undefined) return next()
    const decision = await next()
    const run = runsByToken.get(exec.token)
    if (!run || decision.kind !== 'accept') return decision
    runsByToken.delete(exec.token)
    const extraBlocks: ContentBlock[] = []
    const stopImages = run.latestStopObservation?.images ?? []
    if (run.stopLatched && stopImages.length) {
      try {
        const admitted = await owner.attachments.admitPromptContent(
          stopImages.map(image => ({
            type: 'image' as const,
            data: image.data,
            mediaType: image.mimeType,
            ...(image.name ? { name: image.name } : {}),
          })),
        )
        for (const part of admitted) {
          if (part.type === 'image') extraBlocks.push(part as unknown as ContentBlock)
        }
      } catch (error) {
        const diagnostic = `Stopped-step image delivery failed: ${error instanceof Error ? error.message : String(error)}`.slice(0, MAX_REASON_CHARS)
        run.errors.push(diagnostic)
        if (exec.agent) service.recordRunSummary(exec.agent.id, run.summary())
      }
    }
    const blockText = run.formatFeedbackBlock()
    if (!blockText) return decision
    extraBlocks.unshift({ type: 'text', text: blockText })
    const baseContent = decision.content ?? result.content
    const seen = new Set(baseContent.map(contentKey))
    return {
      kind: 'accept',
      content: [...baseContent, ...extraBlocks.filter(block => {
        const key = contentKey(block)
        if (seen.has(key)) return false
        seen.add(key)
        return true
      })],
      ...(decision.additionalContexts ? { additionalContexts: decision.additionalContexts } : {}),
    }
  })
  return () => {
    for (const run of activeRuns.values()) run.cancelPending()
    activeRuns.clear()
    for (const run of backgroundRuns.values()) run.cancelPending()
    backgroundRuns.clear()
    offExecute()
    offPreExecute()
    offPostExecute()
  }
}
